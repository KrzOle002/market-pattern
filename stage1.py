import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

COLUMNS = {
    "Data": "date",
    "Otwarcie": "open",
    "Najwyzszy": "high",
    "Najnizszy": "low",
    "Zamkniecie": "close",
    "Wolumen": "volume",
}

def load_prices(path):
   df = pd.read_csv(path)
   df = df.rename(columns=COLUMNS)
   df["date"] = pd.to_datetime(df["date"])
   df = df.set_index("date")
   return df["close"]

def load_all(folder):
    prices={}
    for file in Path(folder).glob("*.csv"):
        ticker = file.stem.removesuffix("_d")
        prices[ticker] = load_prices(file)
    return prices

prices = load_all("./data")
table = pd.concat(prices, axis=1, sort=True)
table = table.loc["2015":]

# normalized = table / table.iloc[0] * 100
# normalized.plot(logy=True)
# plt.show()

weekly = table.resample("W-FRI").last()
if weekly.index[-1] > table.index[-1]:
    weekly = weekly.iloc[:-1]
stocks = weekly.drop(columns="wig20")
benchmark = weekly["wig20"]
print(weekly.tail())

weekly_returns = stocks.pct_change().dropna(how="all")
print("=== weekly_returns ===")
print(weekly_returns.tail(10))

winner = weekly_returns.idxmax(axis=1)
print("=== winner ===")
print(winner.tail(10))
