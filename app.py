import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

ticker = "MSFT"
data = yf.download(ticker, period="1y", interval="1d")

data['Day'] = np.arange(len(data))
X = data[['Day']]
y = data['Close']

model = LinearRegression()
model.fit(X, y)

tomorrow_index = np.array([[len(data)]])
prediction = model.predict(tomorrow_index)

print(f"Ticker: {ticker}")
print(f"Current: ${y.iloc[-1]:.2f}")
print(f"AI Prediction: ${prediction[0]:.2f}")