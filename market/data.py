"""
Dane stooq: wczytywanie plików, cache na dysku i budowa tabel tygodniowych.

Tydzień kończy się w środę: decyzja w środę po zamknięciu, kupno w czwartek po otwarciu.
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "pl"
STOCKS_DIR = BASE / "wse stocks"
IND_DIR = BASE / "wse stocks indicators"
INDEX_DIR = BASE / "wse indices"
CACHE_FILE = ROOT / "data" / "cache" / "raw.pkl"

DATA_START = "2008"
WEEK = "W-WED"
INDICATORS = ("pe", "pb", "mv")


def load_prices(path):
    df = pd.read_csv(path)
    df.columns = [c.strip("<>").lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df.set_index("date")[["open", "high", "low", "close", "vol"]]


def _column_table(data, column):
    return pd.concat({t: df[column] for t, df in data.items()}, axis=1, sort=True)


def _load_indicator(kind, tickers):
    series = {}
    for t in tickers:
        path = IND_DIR / f"{t}_{kind}.txt"
        if path.exists() and path.stat().st_size > 0:
            series[t] = load_prices(path)["close"]
    return pd.concat(series, axis=1, sort=True).reindex(columns=tickers)


def _read_files():
    stocks = {f.stem: load_prices(f) for f in STOCKS_DIR.glob("*.txt") if f.stat().st_size > 0}
    raw = {c: _column_table(stocks, c).loc[DATA_START:] for c in ("open", "close", "vol")}
    tickers = list(raw["close"].columns)
    for kind in INDICATORS:
        raw[kind] = _load_indicator(kind, tickers).loc[DATA_START:]
    raw["wig20"] = load_prices(INDEX_DIR / "wig20.txt")["close"]
    return raw


def load_raw():
    """Tabele dzienne (dzień x spółka). Pierwszy raz czyta ~1000 plików, potem bierze cache."""
    if CACHE_FILE.exists():
        return pd.read_pickle(CACHE_FILE)
    raw = _read_files()
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(raw, CACHE_FILE)
    return raw


def clear_cache():
    CACHE_FILE.unlink(missing_ok=True)


def last_date():
    """Ostatni dzień notowań w danych (wg WIG20)."""
    return load_prices(INDEX_DIR / "wig20.txt").index[-1]


def _weekly_last(table, index):
    return table.resample(WEEK).last().reindex(index)


def load_market(universe_size=150, min_size_pct=0.30):
    """
    Zwraca słownik:
      close_w     ceny zamknięcia w środę (tydzień x spółka)
      open_first  pierwsze otwarcie tygodnia, czyli czwartek (tydzień x spółka)
      universe    True/False: czy spółka jest w puli w danym tygodniu
                  (universe_size najpłynniejszych, bez min_size_pct najmniejszych)
      features    słownik cech (każda: tydzień x spółka)
      wig20       WIG20 w środę
    """
    raw = load_raw()
    close_d, open_d, vol_d = raw["close"], raw["open"], raw["vol"]

    close_w = close_d.resample(WEEK).last()
    if close_w.index[-1] > close_d.index[-1]:
        close_w = close_w.iloc[:-1]                       # niedokończony tydzień
    weeks = close_w.index
    open_first = open_d.resample(WEEK).first().reindex(weeks)
    pe_w, pb_w, mv_w = (_weekly_last(raw[k], weeks) for k in INDICATORS)

    turnover = (close_d * vol_d).resample(WEEK).sum().reindex(weeks)
    avg_turnover = turnover.rolling(13, min_periods=13).mean()
    liquid = avg_turnover.rank(axis=1, ascending=False) <= universe_size
    not_tiny = mv_w.rank(axis=1, pct=True) > min_size_pct

    ret_w = close_w.pct_change()
    pe = pe_w.where(pe_w > 0)
    pb = pb_w.where(pb_w > 0)
    features = {
        "ret_1": close_w.pct_change(1),
        "ret_4": close_w.pct_change(4),
        "ret_13": close_w.pct_change(13),
        "ret_26": close_w.pct_change(26),
        "vol_13": ret_w.rolling(13).std(),
        "dist_high_52": close_w / close_w.rolling(52).max() - 1,
        "turnover": np.log(avg_turnover.where(avg_turnover > 0)),
        "max_21": _weekly_last(close_d.pct_change().rolling(21).max(), weeks),
        "ep": 1 / pe,
        "bp": 1 / pb,
        "roe": pb / pe,
        "size": np.log(mv_w.where(mv_w > 0)),
    }
    wig20 = raw["wig20"].resample(WEEK).last().reindex(weeks).ffill()
    return {"close_w": close_w, "open_first": open_first, "universe": liquid & not_tiny,
            "features": features, "wig20": wig20}
