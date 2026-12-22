"""
Wspólne klocki: wczytywanie danych stooq, cechy, pula spółek i model.
Importują je inne skrypty, np.:  from market_lib import load_market, train_ensemble
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor

BASE = Path("data/pl")
STOCKS_DIR = BASE / "wse stocks"
IND_DIR = BASE / "wse stocks indicators"
INDEX_DIR = BASE / "wse indices"

DATA_START = "2008"
WEEK = "W-WED"             # tydzień kończy się w środę
UNIVERSE_SIZE = 150
MIN_SIZE_PCT = 0.30

PRICE_FEATURES = ["ret_1", "ret_4", "ret_13", "ret_26", "vol_13", "dist_high_52", "turnover"]
NEW_FEATURES = PRICE_FEATURES + ["max_21", "ep", "bp", "roe", "size"]


# ================= DANE =================

def load_prices(path):
    df = pd.read_csv(path)
    df.columns = [c.strip("<>").lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df.set_index("date")[["open", "high", "low", "close", "vol"]]


def load_folder(folder):
    return {f.stem: load_prices(f) for f in Path(folder).glob("*.txt") if f.stat().st_size > 0}


def column_table(data, column):
    return pd.concat({t: df[column] for t, df in data.items()}, axis=1, sort=True)


def load_indicator(kind, tickers):
    series = {}
    for t in tickers:
        path = IND_DIR / f"{t}_{kind}.txt"
        if path.exists() and path.stat().st_size > 0:
            series[t] = load_prices(path)["close"]
    return pd.concat(series, axis=1, sort=True)


def weekly_last(table, index):
    return table.resample(WEEK).last().reindex(index)


def load_market(fundamental_lag=0):
    """
    fundamental_lag: o ile tygodni opóźnić C/Z, C/WK i ROE (ostrożność: nie wiemy,
    od kiedy stooq uwzględnia nowe raporty). 0 = bez opóźnienia.
    Wczytuje wszystko i zwraca słownik:
      last_day    ostatni dzień sesji w danych
      close_w     ceny zamknięcia w środę (tydzień x spółka)
      open_first  pierwsze otwarcie tygodnia, czyli czwartek (tydzień x spółka)
      universe    True/False: czy spółka jest w puli w danym tygodniu
      features    słownik cech (każda: tydzień x spółka)
      wig20       WIG20 w środę
    """
    stocks = load_folder(STOCKS_DIR)
    close_d = column_table(stocks, "close").loc[DATA_START:]
    open_d = column_table(stocks, "open").loc[DATA_START:]
    vol_d = column_table(stocks, "vol").loc[DATA_START:]

    close_w = close_d.resample(WEEK).last()
    if close_w.index[-1] > close_d.index[-1]:
        close_w = close_w.iloc[:-1]                       # niedokończony tydzień
    weeks = close_w.index
    open_first = open_d.resample(WEEK).first().reindex(weeks)

    tickers = list(close_d.columns)
    pe_w = weekly_last(load_indicator("pe", tickers).loc[DATA_START:], weeks).reindex(columns=tickers)
    pb_w = weekly_last(load_indicator("pb", tickers).loc[DATA_START:], weeks).reindex(columns=tickers)
    mv_w = weekly_last(load_indicator("mv", tickers).loc[DATA_START:], weeks).reindex(columns=tickers)

    turnover = (close_d * vol_d).resample(WEEK).sum().reindex(weeks)
    avg_turnover = turnover.rolling(13, min_periods=13).mean()
    liquid = avg_turnover.rank(axis=1, ascending=False) <= UNIVERSE_SIZE
    not_tiny = mv_w.rank(axis=1, pct=True) > MIN_SIZE_PCT

    ret_w = close_w.pct_change()
    daily_ret = close_d.pct_change()
    pe = pe_w.where(pe_w > 0).shift(fundamental_lag)
    pb = pb_w.where(pb_w > 0).shift(fundamental_lag)
    features = {
        "ret_1": close_w.pct_change(1),
        "ret_4": close_w.pct_change(4),
        "ret_13": close_w.pct_change(13),
        "ret_26": close_w.pct_change(26),
        "vol_13": ret_w.rolling(13).std(),
        "dist_high_52": close_w / close_w.rolling(52).max() - 1,
        "turnover": np.log(avg_turnover.where(avg_turnover > 0)),
        "max_21": weekly_last(daily_ret.rolling(21).max(), weeks),
        "ep": 1 / pe,
        "bp": 1 / pb,
        "roe": pb / pe,
        "size": np.log(mv_w.where(mv_w > 0)),
    }
    wig20 = load_prices(INDEX_DIR / "wig20.txt")["close"].resample(WEEK).last().reindex(weeks).ffill()
    return {"close_w": close_w, "open_first": open_first, "universe": liquid & not_tiny,
            "features": features, "wig20": wig20, "last_day": close_d.index[-1]}


def holding_returns(close_w, open_first, h):
    """Kupno w czwartek po otwarciu, sprzedaż w środę po zamknięciu, h tygodni później."""
    return close_w.shift(-h) / open_first.shift(-1) - 1


def to_long(features, target, universe):
    cols = {n: t.where(universe).rank(axis=1, pct=True).stack() for n, t in features.items()}
    long = pd.DataFrame(cols)
    tgt = target.where(universe)
    long["target"] = tgt.sub(tgt.mean(axis=1), axis=0).stack()
    long.index.names = ["date", "ticker"]
    return long.dropna(subset=PRICE_FEATURES, how="all")


def trade_cost(avg_weekly_turnover):
    """Średni tygodniowy obrót (zł) -> szacowany koszt jednej transakcji (połowa spreadu + poślizg)."""
    daily = avg_weekly_turnover / 5
    cost = np.select([daily > 20e6, daily > 5e6, daily > 1e6], [0.001, 0.002, 0.004], default=0.007)
    return pd.DataFrame(cost, index=avg_weekly_turnover.index, columns=avg_weekly_turnover.columns)


# ================= MODEL =================

def make_model(seed):
    return HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=300, random_state=seed,
    )


def train_ensemble(long, feature_names, h, until, seeds):
    """Uczy len(seeds) modeli na tygodniach, których wynik był znany przed datą `until`."""
    dates = long.index.get_level_values("date")
    all_dates = dates.unique().sort_values()
    known = all_dates[all_dates < pd.Timestamp(until)][:-h]
    train = long[dates.isin(known) & long["target"].notna()]
    models = [make_model(s).fit(train[feature_names], train["target"]) for s in seeds]
    return models, known[-1]


def predict_ensemble(models, X):
    """Średnia przewidywań wszystkich modeli."""
    return sum(m.predict(X) for m in models) / len(models)
