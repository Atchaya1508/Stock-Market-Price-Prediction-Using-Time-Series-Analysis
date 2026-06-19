import pandas as pd
import numpy as np
import yfinance as yf
import ta

ticker = "AAPL"

df = yf.download(
    ticker,
    start="2015-01-01",
    end="2025-12-31",
    auto_adjust=True
)

df.columns = df.columns.get_level_values(0)
print(df.columns)
print(df.head())
close = df["Close"]
# Technical Indicators

df["RSI"] = ta.momentum.RSIIndicator(
    df["Close"]
).rsi()

df["EMA20"] = ta.trend.EMAIndicator(
    df["Close"],
    window=20
).ema_indicator()

df["SMA20"] = df["Close"].rolling(20).mean()

macd = ta.trend.MACD(df["Close"])

df["MACD"] = macd.macd()

bb = ta.volatility.BollingerBands(
    df["Close"]
)

df["BB_High"] = bb.bollinger_hband()
df["BB_Low"] = bb.bollinger_lband()

df.dropna(inplace=True)
features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "RSI",
    "EMA20",
    "SMA20",
    "MACD",
    "BB_High",
    "BB_Low"
]

data = df[features]
from sklearn.preprocessing import MinMaxScaler
split_index = int(len(data) * 0.8)

train_data = data[:split_index]
test_data = data[split_index:]
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)

TIME_STEP = 120

# Training Data
X_train = []
y_train = []

for i in range(TIME_STEP, len(train_scaled)):
    X_train.append(train_scaled[i-TIME_STEP:i])
    y_train.append(train_scaled[i, 3])

X_train = np.array(X_train)
y_train = np.array(y_train)

# Test Data
combined = np.vstack(
    (train_scaled[-TIME_STEP:], test_scaled)
)

X_test = []
y_test = []

for i in range(TIME_STEP, len(combined)):
    X_test.append(combined[i-TIME_STEP:i])
    y_test.append(combined[i, 3])

X_test = np.array(X_test)
y_test = np.array(y_test)
test_dates = test_data.index
print("Train Shape:", X_train.shape)
print("Test Shape :", X_test.shape)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    Bidirectional,
    LSTM
)

from tensorflow.keras import Input

model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),

    Bidirectional(
        LSTM(128, return_sequences=True)
    ),

    Dropout(0.3),

    Bidirectional(
        LSTM(64)
    ),

    Dropout(0.3),

    Dense(32, activation="relu"),

    Dense(1)
])
model.compile(
    optimizer="adam",
    loss="mse"
)

model.summary()
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)
checkpoint = ModelCheckpoint(
    "best_stock_model.keras",
    save_best_only=True,
    monitor="val_loss"
)
history = model.fit(
    X_train,
    y_train,
    validation_split=0.1,
    epochs=50,
    batch_size=128,
    callbacks=[early_stop, checkpoint]
)
predictions = model.predict(X_test)
predictions = predictions.flatten()
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

mae = mean_absolute_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

print("RMSE:", rmse)
print("MAE :", mae)
print("R²  :", r2)
import matplotlib.pyplot as plt

plt.figure(figsize=(15,6))

plt.plot(
    test_dates[:len(y_test)],
    y_test,
    label="Actual"
)

plt.plot(
    test_dates[:len(predictions)],
    predictions,
    label="Predicted"
)
import matplotlib.dates as mdates

plt.gca().xaxis.set_major_formatter(
    mdates.DateFormatter('%b-%Y')
)

plt.gca().xaxis.set_major_locator(
    mdates.MonthLocator(interval=3)
)

plt.xticks(rotation=45)
plt.legend()

plt.title(
    "BiLSTM Stock Prediction"
)

plt.show()
actual_direction = np.diff(y_test.flatten()) > 0
pred_direction = np.diff(predictions.flatten()) > 0

direction_accuracy = (
    actual_direction == pred_direction
).mean()

print(
    f"Direction Accuracy: {direction_accuracy*100:.2f}%"
)