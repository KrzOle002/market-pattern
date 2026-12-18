"""
Porównanie kilku wariantów (ziaren) tego samego modelu, rok po roku.

Zasady jak w grze: handel od środy do środy, 5 spółek po 20%, koszt 0,1% za transakcję.
Walk-forward: na początku każdego roku model uczy się od nowa na wszystkim, co było
wiadomo do końca poprzedniego roku, i przez cały rok jest zamrożony.

Wynik: tabela w terminalu + wykres (krzywe kapitału i wyniki rok po roku),
zapisany też jako seeds_compare.png.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor

# ================= USTAWIENIA =================

BASE = Path("data/pl")
STOCKS_DIR = BASE / "wse stocks"
INDEX_DIR = BASE / "wse indices"

DATA_START = "2008"
FIRST_YEAR = 2015
SEEDS = list(range(10))     # 10 wariantów modelu
UNIVERSE_SIZE = 60
TOP_N = 5
COST = 0.001
WEEK = "W-WED"              # handel od środy do środy

# Kolory: warianty szare (tło), reszta z palety kategorycznej w stałej kolejności
GRAY = "#b4b4b4"
C_ENSEMBLE = "#257de0"      # niebieski
C_EQUAL = "#f47230"         # pomarańczowy
C_WIG20 = "#00b894"         # morski


# ================= DANE =================

def load_prices(path):
    df = pd.read_csv(path)
    df.columns = [c.strip("<>").lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df.set_index("date")[["open", "high", "low", "close", "vol"]]


def load_folder(folder):
    return {f.stem: load_prices(f) for f in Path(folder).glob("*.txt")}


def column_table(data, column):
    return pd.concat({t: df[column] for t, df in data.items()}, axis=1, sort=True)


def to_weekly(table):
    weekly = table.resample(WEEK).last()
    if weekly.index[-1] > table.index[-1]:
        weekly = weekly.iloc[:-1]
    return weekly


# ================= CECHY =================

def build_features(prices, avg_turnover):
    ret = prices.pct_change()
    return {
        "ret_1": prices.pct_change(1),
        "ret_4": prices.pct_change(4),
        "ret_13": prices.pct_change(13),
        "ret_26": prices.pct_change(26),
        "vol_13": ret.rolling(13).std(),
        "dist_high_52": prices / prices.rolling(52).max() - 1,
        "turnover": np.log(avg_turnover.where(avg_turnover > 0)),
    }


def build_target(prices):
    next_ret = prices.pct_change().shift(-1)
    return next_ret.sub(next_ret.mean(axis=1), axis=0)


def to_long(features, target, universe):
    columns = {n: t.where(universe).rank(axis=1, pct=True).stack() for n, t in features.items()}
    long = pd.DataFrame(columns)
    long["target"] = target.where(universe).stack()
    long.index.names = ["date", "ticker"]
    return long.dropna(subset=list(features.keys()), how="all")


# ================= SYMULATOR =================

def backtest(weekly_returns, weights, cost):
    weights = weights.shift(1)
    gross = (weights * weekly_returns).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1)
    return gross - turnover * cost


def top_n_weights(predictions, top_n):
    rank = predictions.rank(axis=1, ascending=False)
    return (rank <= top_n).astype(float) / top_n


# ================= WALK-FORWARD ROK PO ROKU =================

def yearly_walk_forward(long, feature_names, years, seeds):
    """
    Zwraca słownik {seed: przewidywania (tydzień x spółka)}.
    Dla roku Y model uczy się na tygodniach, których wynik był znany przed 1 stycznia Y.
    """
    dates = long.index.get_level_values("date")
    all_dates = dates.unique().sort_values()
    preds = {s: {} for s in seeds}

    for year in years:
        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year + 1}-01-01")
        last_train = all_dates[all_dates < start][-2]          # jego cel = tydzień przed startem
        train = long[dates <= last_train].dropna()
        test_dates = all_dates[(all_dates >= start) & (all_dates < end)]
        if len(test_dates) == 0:
            continue
        X_test = {d: long.xs(d, level="date")[feature_names].dropna() for d in test_dates}

        for seed in seeds:
            model = HistGradientBoostingRegressor(
                max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                min_samples_leaf=200, random_state=seed,
            )
            model.fit(train[feature_names], train["target"])
            for d, X in X_test.items():
                preds[seed][d] = pd.Series(model.predict(X), index=X.index)
        print(f"  {year}: nauczono {len(seeds)} wariantów na {len(train)} przykładach")

    return {s: pd.DataFrame(p).T.sort_index() for s, p in preds.items()}


# ================= URUCHOMIENIE =================

print("Wczytywanie danych...")
stocks = load_folder(STOCKS_DIR)
close = column_table(stocks, "close").loc[DATA_START:]
vol = column_table(stocks, "vol").loc[DATA_START:]
prices = to_weekly(close)

turnover = (close * vol).resample(WEEK).sum().reindex(prices.index)
avg_turnover = turnover.rolling(13, min_periods=13).mean()
universe = avg_turnover.rank(axis=1, ascending=False) <= UNIVERSE_SIZE

features = build_features(prices, avg_turnover)
long = to_long(features, build_target(prices), universe)
feature_names = list(features.keys())

last_year = prices.index[-1].year
years = list(range(FIRST_YEAR, last_year + 1))
print(f"Walk-forward {FIRST_YEAR}-{last_year}, {len(SEEDS)} wariantów...")
preds = yearly_walk_forward(long, feature_names, years, SEEDS)

# ---- Symulacja każdego wariantu, średniej z wariantów i dwóch poprzeczek ----
weekly_returns = prices.ffill().pct_change()
test_index = preds[SEEDS[0]].index

def run(weights):
    w = weights.reindex(index=test_index, columns=prices.columns, fill_value=0.0)
    return backtest(weekly_returns.loc[test_index], w, COST)

results = {f"ziarno_{s}": run(top_n_weights(preds[s], TOP_N)) for s in SEEDS}
ensemble_pred = sum(preds[s] for s in SEEDS) / len(SEEDS)     # średnia przewidywań
results["srednia_modeli"] = run(top_n_weights(ensemble_pred, TOP_N))
eq = universe.loc[test_index].astype(float)
results["rowne_wagi"] = run(eq.div(eq.sum(axis=1), axis=0).fillna(0.0))

wig20 = to_weekly(load_prices(INDEX_DIR / "wig20.txt")[["close"]])["close"]
results["wig20"] = wig20.reindex(prices.index).ffill().pct_change().loc[test_index]

results = pd.DataFrame(results).iloc[1:]       # pierwszy tydzień: jeszcze nic nie trzymamy
equity = (1 + results).cumprod() * 100
yearly = ((1 + results).groupby(results.index.year).prod() - 1) * 100

seed_cols = [f"ziarno_{s}" for s in SEEDS]

# ---- Tabela ----
table = pd.DataFrame({
    "najgorsze ziarno": yearly[seed_cols].min(axis=1),
    "najlepsze ziarno": yearly[seed_cols].max(axis=1),
    "srednia modeli": yearly["srednia_modeli"],
    "rowne wagi": yearly["rowne_wagi"],
    "WIG20": yearly["wig20"],
}).round(1)
print("\n=== Wynik rok po roku, % ===")
print(table.to_string())

final = equity.iloc[-1]
print("\n=== Ze 100 zł na koniec ===")
print(f"  warianty modelu:  od {final[seed_cols].min():.0f} do {final[seed_cols].max():.0f}")
print(f"  średnia modeli:   {final['srednia_modeli']:.0f}")
print(f"  równe wagi:       {final['rowne_wagi']:.0f}")
print(f"  WIG20:            {final['wig20']:.0f}")
beats = (yearly[seed_cols].gt(yearly["rowne_wagi"], axis=0)).mean(axis=1) * 100
print("\nW ilu % wariantów model pobił równe wagi, rok po roku:")
print(beats.round(0).astype(int).to_string())

# ---- Wykres ----
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9), height_ratios=[1.1, 1])

for c in seed_cols:
    ax1.plot(equity.index, equity[c], color=GRAY, linewidth=1, alpha=0.8)
ax1.plot([], [], color=GRAY, linewidth=1, label=f"{len(SEEDS)} wariantów modelu")
ax1.plot(equity.index, equity["srednia_modeli"], color=C_ENSEMBLE, linewidth=2, label="średnia modeli")
ax1.plot(equity.index, equity["rowne_wagi"], color=C_EQUAL, linewidth=2, label=f"równe wagi ({UNIVERSE_SIZE} spółek)")
ax1.plot(equity.index, equity["wig20"], color=C_WIG20, linewidth=2, label="WIG20")
ax1.set_yscale("log")
ticks = [50, 100, 200, 500, 1000, 2000]
ax1.set_yticks(ticks, labels=[str(t) for t in ticks])
ax1.minorticks_off()
ax1.set_title(f"Ze 100 zł od {FIRST_YEAR}: top {TOP_N}, handel środa–środa, koszt {COST:.1%}", loc="left")
ax1.grid(axis="y", color="#e6e6e6", linewidth=0.8)
ax1.legend(frameon=False, loc="upper left")
for side in ("top", "right"):
    ax1.spines[side].set_visible(False)

x = np.arange(len(yearly))
w = 0.26
ax2.bar(x - w, yearly["srednia_modeli"], w, color=C_ENSEMBLE, label="średnia modeli")
ax2.bar(x, yearly["rowne_wagi"], w, color=C_EQUAL, label="równe wagi")
ax2.bar(x + w, yearly["wig20"], w, color=C_WIG20, label="WIG20")
for i, year in enumerate(yearly.index):          # każdy wariant jako szara kropka
    ax2.scatter(np.full(len(seed_cols), i - w), yearly.loc[year, seed_cols],
                color="#6b6b6b", s=14, zorder=3, linewidths=0)
ax2.scatter([], [], color="#6b6b6b", s=14, label="pojedyncze warianty")
ax2.axhline(0, color="#999999", linewidth=0.8)
ax2.set_xticks(x, labels=[str(y) for y in yearly.index])
ax2.set_ylabel("% w roku")
ax2.set_title("Rok po roku (kropki = rozrzut między wariantami)", loc="left")
ax2.grid(axis="y", color="#e6e6e6", linewidth=0.8)
ax2.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08))
for side in ("top", "right"):
    ax2.spines[side].set_visible(False)

fig.tight_layout()
fig.savefig("seeds_compare.png", dpi=120)
plt.show()
