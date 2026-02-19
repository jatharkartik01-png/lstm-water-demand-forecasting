import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense


df = pd.read_csv("water_demand_dataset.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

print("Dataset Loaded")
print(df.head())


features = df[["Temperature", "Rainfall", "Population", "Water_Consumption"]]

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(features)


sequence_length = 30

X = []
y = []

for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i - sequence_length : i])
    y.append(scaled_data[i, 3])  # Water_Consumption

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)


split = int(0.8 * len(X))

X_train = X[:split]
X_test = X[split:]
y_train = y[:split]
y_test = y[split:]

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


model = Sequential()

model.add(LSTM(64, return_sequences=True, input_shape=(X.shape[1], X.shape[2])))
model.add(LSTM(32))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mse")

model.summary()


history = model.fit(
    X_train, y_train, epochs=20, batch_size=16, validation_data=(X_test, y_test)
)


predictions = model.predict(X_test)

# Reverse scaling for Water_Consumption only
dummy = np.zeros((len(predictions), 4))
dummy[:, 3] = predictions[:, 0]
predictions_rescaled = scaler.inverse_transform(dummy)[:, 3]

dummy2 = np.zeros((len(y_test), 4))
dummy2[:, 3] = y_test
y_test_rescaled = scaler.inverse_transform(dummy2)[:, 3]


mae = mean_absolute_error(y_test_rescaled, predictions_rescaled)
rmse = np.sqrt(mean_squared_error(y_test_rescaled, predictions_rescaled))

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))


plt.figure(figsize=(12, 6))
plt.plot(y_test_rescaled, label="Actual")
plt.plot(predictions_rescaled, label="Predicted")
plt.title("Actual vs Predicted Water Consumption")
plt.legend()
plt.show()
