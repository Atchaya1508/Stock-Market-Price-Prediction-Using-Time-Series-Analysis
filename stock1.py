"""
AAPL Next-Day Direction Prediction — Improved Version
-------------------------------------------------------
Key improvements over the original price-regression approach:
  1. Predicts direction (up/down) directly via classification,
     instead of deriving direction from a price regression.
  2. Benchmarks the model against a naive persistence baseline
     and a majority-class baseline, so results are honest and
     interpretable (an accuracy number means nothing alone).
  3. Uses log returns + rolling volatility instead of raw price/
     returns, which are more stationary and standard for this
     type of financial sequence modeling.
  4. Scaler is fit ONLY on training data to avoid any leakage
     from future data into the feature scale.
  5. Reports F1 score alongside accuracy, since direction data
     is often class-imbalanced.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import ta
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Bidirectional, LSTM, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# ----------------------------------------------------------------
# 1. Data download
# ----------------------------------------------------------------
TICKER = "AAPL"
TRAIN_START, TRAIN_END = "2015-01-01", "2024-12-31"
TEST_START, TEST_END = "2025-01-01", "2026-01-01"
TIME_STEP = 60

train_raw = yf.download(TICKER, start=TRAIN_START, end=TRAIN_END, auto_adjust=True)
test_raw = yf.download(TICKER, start=TEST_START, end=TEST_END, auto_adjust=True)
train_raw.columns = train_raw.columns.get_level_values(0)
test_raw.columns = test_raw.columns.get_level_values(0)


# ----------------------------------------------------------------
# 2. Feature engineering
# ----------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["RSI"] = ta.momentum.RSIIndicator(df["Close"]).rsi()
    df["EMA20"] = ta.trend.EMAIndicator(df["Close"], window=20).ema_indicator()
    df["SMA20"] = df["Close"].rolling(20).mean()

    macd = ta.trend.MACD(df["Close"])
    df["MACD"] = macd.macd()

    bb = ta.volatility.BollingerBands(df["Close"])
    df["BB_High"] = bb.bollinger_hband()
    df["BB_Low"] = bb.bollinger_lband()

    df["ATR"] = ta.volatility.AverageTrueRange(
        df["High"], df["Low"], df["Close"]
    ).average_true_range()

    df["OBV"] = ta.volume.OnBalanceVolumeIndicator(
        df["Close"], df["Volume"]
    ).on_balance_volume()

    # Log returns are more stationary than raw price/percent returns
    df["LogReturn_1d"] = np.log(df["Close"] / df["Close"].shift(1))
    df["LogReturn_5d"] = np.log(df["Close"] / df["Close"].shift(5))
    df["Volatility_10d"] = df["LogReturn_1d"].rolling(10).std()

    # Targets
    df["Target_Direction"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    df.dropna(inplace=True)
    return df


train_df = add_features(train_raw)
test_df = add_features(test_raw)

FEATURES = [
    "Open", "High", "Low", "Close", "Volume",
    "RSI", "EMA20", "SMA20", "MACD", "BB_High", "BB_Low",
    "ATR", "OBV", "LogReturn_1d", "LogReturn_5d", "Volatility_10d",
]

# ----------------------------------------------------------------
# 3. Scaling — fit on train only
# ----------------------------------------------------------------
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_df[FEATURES])
test_scaled = scaler.transform(test_df[FEATURES])


def make_sequences(feat_scaled, direction_target, time_step):
    X, y = [], []
    for i in range(time_step, len(feat_scaled)):
        X.append(feat_scaled[i - time_step:i])
        y.append(direction_target[i])
    return np.array(X), np.array(y)


X_train, y_train = make_sequences(
    train_scaled, train_df["Target_Direction"].values, TIME_STEP
)

# Stitch the tail of train onto test so the first test sequences have history
combined_scaled = np.vstack([train_scaled[-TIME_STEP:], test_scaled])
combined_dir = np.concatenate(
    [train_df["Target_Direction"].values[-TIME_STEP:], test_df["Target_Direction"].values]
)
X_test, y_test = make_sequences(combined_scaled, combined_dir, TIME_STEP)

print("Train shape:", X_train.shape, " Test shape:", X_test.shape)
print(f"Train 'up' ratio: {y_train.mean():.3f}  Test 'up' ratio: {y_test.mean():.3f}")

# ----------------------------------------------------------------
# 4. Model — direction classifier
# ----------------------------------------------------------------
model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.3),
    Bidirectional(LSTM(32)),
    Dropout(0.3),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid"),  # P(next day is "up")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
checkpoint = ModelCheckpoint("best_direction_model.keras", save_best_only=True, monitor="val_loss")
lr_scheduler = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1)

history = model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=50,
    batch_size=128,
    callbacks=[early_stop, checkpoint, lr_scheduler],
)

# ----------------------------------------------------------------
# 5. Evaluation vs naive baselines
# ----------------------------------------------------------------
pred_proba = model.predict(X_test).flatten()
pred_dir = (pred_proba > 0.5).astype(int)

model_acc = accuracy_score(y_test, pred_dir)
model_f1 = f1_score(y_test, pred_dir)
model_precision = precision_score(y_test, pred_dir)
model_recall = recall_score(y_test, pred_dir)

# Baseline 1: persistence — predict today's direction repeats tomorrow
persistence_pred = np.roll(y_test, 1)
persistence_pred[0] = y_test[0]
persistence_acc = accuracy_score(y_test, persistence_pred)

# Baseline 2: always predict the majority class seen in training
majority_class = int(y_train.mean() > 0.5)
majority_pred = np.full_like(y_test, majority_class)
majority_acc = accuracy_score(y_test, majority_pred)

print("\n--- RESULTS ---")
print(f"Model Accuracy          : {model_acc*100:.2f}%")
print(f"Model F1 Score          : {model_f1:.4f}")
print(f"Model Precision         : {model_precision:.4f}")
print(f"Model Recall            : {model_recall:.4f}")
print(f"Persistence Baseline    : {persistence_acc*100:.2f}%")
print(f"Majority-Class Baseline : {majority_acc*100:.2f}%")

if model_acc > max(persistence_acc, majority_acc):
    print("\n✅ Model beats both naive baselines.")
else:
    print("\n⚠️  Model does NOT beat naive baselines — treat this as a negative/learning result.")

# ----------------------------------------------------------------
# 6. Plot predicted probability vs threshold
# ----------------------------------------------------------------
plot_dates = test_df.index  # aligned with y_test / pred_dir / pred_proba
 
fig, ax1 = plt.subplots(figsize=(15, 6))
 
# Actual closing price on the primary (left) axis
ax1.plot(plot_dates, test_df["Close"], label="Actual Close Price", color="steelblue")
ax1.set_xlabel("Date")
ax1.set_ylabel("Price (USD)", color="steelblue")
ax1.tick_params(axis="y", labelcolor="steelblue")
 
# Predicted P(up) on the secondary (right) axis — different units, so it
# needs its own scale rather than sharing the price axis
ax2 = ax1.twinx()
ax2.plot(plot_dates, pred_proba, label="Predicted P(Up)", color="darkorange", alpha=0.6)
ax2.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Decision threshold")
ax2.set_ylabel("Predicted Probability of Up Move", color="darkorange")
ax2.set_ylim(0, 1)
ax2.tick_params(axis="y", labelcolor="darkorange")
 
# Combine legends from both axes into one
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
 
plt.title(f"{TICKER} 2025 — Actual Price vs. Predicted Up-Probability")
plt.tight_layout()
plt.show()
 

# ----------------------------------------------------------------
# Further improvements to consider (not implemented here):
#   - Walk-forward / rolling-window cross-validation instead of a
#     single train/test split, to check stability across regimes.
#   - Train across multiple tickers/sectors to increase data volume
#     and test generalization beyond a single stock.
#   - Try class weighting if train/test 'up' ratios are imbalanced.
#   - Try an attention layer on top of the LSTM outputs.
#   - Compare against a simple gradient-boosted tree baseline
#     (e.g., XGBoost) — often competitive with deep learning here
#     and much faster to iterate on.
# ----------------------------------------------------------------