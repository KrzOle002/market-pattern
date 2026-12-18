import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("data/pl")
STOCKS_DIR = BASE / "wse stocks"
INDEX_DIR = BASE / "wse indices"

START = "2015"
UNIVERSE_SIZE = 60  
COST = 0.001         

def load_prices(path):
    """Jeden plik stooq (.txt) -> tabela open/high/low/close/vol z datami w indeksie."""
    df = pd.read_csv(path)
    df.columns = [c.strip("<>").lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df = df.set_index("date")
    return df[["open", "high", "low", "close", "vol"]]


def load_folder(folder):
    """Wszystkie pliki z folderu -> słownik {ticker: tabela}."""
    data = {}
    for file in Path(folder).glob("*.txt"):
        data[file.stem] = load_prices(file)
    return data


def column_table(data, column):
    """Ze słownika tabel robi jedną tabelę jednej kolumny: wiersz = dzień, kolumna = spółka."""
    return pd.concat({t: df[column] for t, df in data.items()}, axis=1, sort=True)


def to_weekly(table):
    """Ceny dzienne -> piątkowe, bez niedokończonego bieżącego tygodnia."""
    weekly = table.resample("W-FRI").last()
    if weekly.index[-1] > table.index[-1]:
        weekly = weekly.iloc[:-1]
    return weekly


def liquid_universe(close, vol, weeks_index, n, lookback_weeks=13):
    """
    Dla KAŻDEGO tygodnia: True dla n spółek z największym średnim obrotem (cena * wolumen)
    z ostatnich lookback_weeks tygodni. Liczone tylko z danych znanych w tamtym tygodniu,
    więc w 2016 w puli są spółki duże w 2016, a nie dzisiejsze.
    """
    turnover = (close * vol).resample("W-FRI").sum()
    avg = turnover.rolling(lookback_weeks, min_periods=lookback_weeks).mean()
    avg = avg.reindex(weeks_index)
    return avg.rank(axis=1, ascending=False) <= n


def build_features(prices):
    ret_1 = prices.pct_change(1)
    ret_4 = prices.pct_change(4)
    target = ret_1.shift(-1)
    return ret_1, ret_4, target
# ================= SYMULATOR =================

def backtest(weekly_returns, weights, cost):
    """Tygodniowe zwroty strategii PO kosztach. Wagi z piątku T działają w tygodniu T+1."""
    weights = weights.shift(1)
    gross = (weights * weekly_returns).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1)
    return gross - turnover * cost


# ================= STRATEGIE (każda zwraca tabelę wag) =================

def momentum_weights(prices, universe, lookback, top_n):
    """top_n spółek z puli, które najbardziej urosły przez ostatnie lookback tygodni."""
    score = prices.pct_change(lookback).where(universe)   # poza pulą -> NaN, czyli nie bierzemy
    rank = score.rank(axis=1, ascending=False)
    return (rank <= top_n).astype(float) / top_n


def equal_weights(universe):
    """Wszystkie spółki z puli po równo."""
    w = universe.astype(float)
    return w.div(w.sum(axis=1), axis=0).fillna(0.0)


def rebalance_every(weights, weeks):
    """Zmieniaj skład tylko co `weeks` tygodni; pomiędzy trzymaj to samo."""
    keep = np.arange(len(weights)) % weeks == 0
    return weights[keep].reindex(weights.index).ffill()


# ================= URUCHOMIENIE =================

stocks_data = load_folder(STOCKS_DIR)
close = column_table(stocks_data, "close")
vol = column_table(stocks_data, "vol")
print("Wczytano spółek:", close.shape[1])

prices = to_weekly(close).loc[START:]
universe = liquid_universe(close, vol, prices.index, n=UNIVERSE_SIZE)
weekly_returns = prices.pct_change()

benchmark = to_weekly(load_prices(INDEX_DIR / "wig20.txt")[["close"]])["close"].loc[START:]

strategies = {
    "mom_1t_top5":       momentum_weights(prices, universe, lookback=1, top_n=5),
    "mom_13t_top5_mies": rebalance_every(momentum_weights(prices, universe, 13, 5), 4),
    "rowne_wagi":        equal_weights(universe),
}

results = pd.DataFrame({
    name: backtest(weekly_returns, weights, COST)
    for name, weights in strategies.items()
})
results["wig20"] = benchmark.pct_change()
results = results.dropna()

equity = (1 + results).cumprod() * 100
print("=== ile jest ze 100 zł na koniec ===")
print(equity.iloc[-1].round(1))

equity.plot(logy=True, title=f"{UNIVERSE_SIZE} najpłynniejszych spółek, koszt {COST:.1%}")
plt.show()

ret_1, ret_4, target = build_features(prices)

check = pd.DataFrame({
    "ret_1": ret_1["pko"],
    "ret_4": ret_4["pko"],
    "target": target["pko"],
})
print(check.tail(5).round(4))