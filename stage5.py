"""
Etap 5: tydzień kontra miesiąc, stare cechy kontra nowe (z chińskich badań).

Handel jak u kolegi:
  - decyzja w środę po zamknięciu (dane do środy włącznie),
  - KUPNO w czwartek po cenie otwarcia,
  - SPRZEDAŻ w środę po cenie zamknięcia (po 1 tygodniu albo po 4 tygodniach),
  - za każdym razem sprzedajemy wszystko i kupujemy od nowa (2 transakcje na okres).

Pula: 150 najpłynniejszych spółek bez 30% najmniejszych (wydmuszki, duży spread).

Nowe cechy:
  - max_21: największy dzienny wzrost w ostatnim miesiącu (efekt "loterii"),
  - ep = 1 / (C/Z), bp = 1 / (C/WK): taniość,
  - roe = (C/WK) / (C/Z): rentowność,
  - size: log kapitalizacji.

Ocena: 10 wariantów modelu (ziarna) + średnia ich przewidywań, walk-forward rok po roku.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor

# ================= USTAWIENIA =================

BASE = Path("data/pl")
STOCKS_DIR = BASE / "wse stocks"
IND_DIR = BASE / "wse stocks indicators"
INDEX_DIR = BASE / "wse indices"

DATA_START = "2008"
FIRST_YEAR = 2015
SEEDS = list(range(10))
UNIVERSE_SIZE = 150        # najpłynniejsze spółki...
MIN_SIZE_PCT = 0.30        # ...bez 30% najmniejszych (wg kapitalizacji)
TOP_N = 5
COST = 0.001               # koszt jednej transakcji (spread + poślizg)
WEEK = "W-WED"
HORIZONS = {"tydzien": 1, "miesiac": 4}   # ile tygodni trzymamy spółki

PRICE_FEATURES = ["ret_1", "ret_4", "ret_13", "ret_26", "vol_13", "dist_high_52", "turnover"]
NEW_FEATURES = PRICE_FEATURES + ["max_21", "ep", "bp", "roe", "size"]
FEATURE_SETS = {"stare_cechy": PRICE_FEATURES, "nowe_cechy": NEW_FEATURES}


# ================= DANE =================

def load_prices(path):
    df = pd.read_csv(path)
    df.columns = [c.strip("<>").lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df.set_index("date")[["open", "high", "low", "close", "vol"]]


def load_folder(folder):
    # puste pliki (zdarzają się w paczce stooq) pomijamy
    return {f.stem: load_prices(f) for f in Path(folder).glob("*.txt") if f.stat().st_size > 0}


def column_table(data, column):
    return pd.concat({t: df[column] for t, df in data.items()}, axis=1, sort=True)


def load_indicator(kind, tickers):
    """Pliki typu pko_pe.txt -> tabela (dzień x spółka). kind: 'pe', 'pb' albo 'mv'."""
    series = {}
    for t in tickers:
        path = IND_DIR / f"{t}_{kind}.txt"
        if path.exists() and path.stat().st_size > 0:   # puste pliki pomijamy
            series[t] = load_prices(path)["close"]
    return pd.concat(series, axis=1, sort=True)


def weekly_last(table, index):
    """Ostatnia wartość w każdym tygodniu (środa lub wcześniejszy dzień sesji)."""
    return table.resample(WEEK).last().reindex(index)


# ================= CECHY =================

def build_features(close_w, close_d, avg_turnover, pe_w, pb_w, mv_w):
    ret_w = close_w.pct_change()
    daily_ret = close_d.pct_change()
    pe = pe_w.where(pe_w > 0)      # ujemne/zerowe C/Z (straty) traktujemy jako brak
    pb = pb_w.where(pb_w > 0)
    return {
        "ret_1": close_w.pct_change(1),
        "ret_4": close_w.pct_change(4),
        "ret_13": close_w.pct_change(13),
        "ret_26": close_w.pct_change(26),
        "vol_13": ret_w.rolling(13).std(),
        "dist_high_52": close_w / close_w.rolling(52).max() - 1,
        "turnover": np.log(avg_turnover.where(avg_turnover > 0)),
        "max_21": weekly_last(daily_ret.rolling(21).max(), close_w.index),
        "ep": 1 / pe,
        "bp": 1 / pb,
        "roe": pb / pe,
        "size": np.log(mv_w.where(mv_w > 0)),
    }


def holding_returns(close_w, open_first, h):
    """Kupno w czwartek po otwarciu, sprzedaż w środę po zamknięciu, h tygodni później."""
    return close_w.shift(-h) / open_first.shift(-1) - 1


def to_long(features, target, universe):
    """Tabele (tydzień x spółka) -> długa tabela; cechy jako pozycja w rankingu danego tygodnia."""
    cols = {n: t.where(universe).rank(axis=1, pct=True).stack() for n, t in features.items()}
    long = pd.DataFrame(cols)
    tgt = target.where(universe)
    long["target"] = tgt.sub(tgt.mean(axis=1), axis=0).stack()   # przewaga nad średnią z puli
    long.index.names = ["date", "ticker"]
    return long.dropna(subset=PRICE_FEATURES, how="all")


# ================= MODEL I WALK-FORWARD =================

def make_model(seed):
    return HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=300, random_state=seed,
    )


def yearly_walk_forward(long, feature_names, h, years, seeds):
    """
    Na początku każdego roku model uczy się od nowa na tygodniach, których wynik
    (h tygodni do przodu) był już znany. Zwraca {seed: przewidywania (tydzień x spółka)}.
    """
    dates = long.index.get_level_values("date")
    all_dates = dates.unique().sort_values()
    preds = {s: {} for s in seeds}
    for year in years:
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        known = all_dates[all_dates < start][:-h]          # cel znany przed startem roku
        train = long[dates.isin(known) & long["target"].notna()]
        test_dates = all_dates[(all_dates >= start) & (all_dates < end)]
        X_test = {d: long.xs(d, level="date")[feature_names] for d in test_dates}
        for seed in seeds:
            model = make_model(seed).fit(train[feature_names], train["target"])
            for d, X in X_test.items():
                preds[seed][d] = pd.Series(model.predict(X), index=X.index)
    return {s: pd.DataFrame(p).T.sort_index() for s, p in preds.items()}


def strategy_returns(pred, R_h, h, all_dates):
    """
    Co h tygodni: kup TOP_N spółek z najwyższym przewidywaniem, trzymaj h tygodni.
    Zwraca serię zwrotów okresów, z datą sprzedaży jako indeksem.
    """
    out = {}
    pos = {d: i for i, d in enumerate(all_dates)}
    for d in pred.index[::h]:
        realized = R_h.loc[d]
        if realized.notna().sum() == 0 or pos[d] + h >= len(all_dates):
            continue                                   # okres jeszcze się nie skończył
        top = pred.loc[d].dropna().nlargest(TOP_N).index
        r = realized[top].fillna(0.0).mean() - 2 * COST   # sprzedaż + kupno
        out[all_dates[pos[d] + h]] = r
    return pd.Series(out)


def random_baseline(R_h, h, decision_weeks, all_weeks, runs=200, seed=0):
    """
    Uczciwa poprzeczka: zamiast modelu wybieramy 5 spółek z puli LOSOWO,
    z tym samym harmonogramem i kosztami. Zwraca wyniki końcowe (ze 100 zł) z `runs` prób.
    """
    pos = {d: i for i, d in enumerate(all_weeks)}
    periods = []
    for d in decision_weeks:
        if pos[d] + h >= len(all_weeks):
            continue
        r = R_h.loc[d][universe.loc[d]].dropna().to_numpy()
        if len(r) >= TOP_N:
            periods.append(r)
    rng = np.random.default_rng(seed)
    finals = []
    for _ in range(runs):
        growth = 1.0
        for r in periods:
            growth *= 1 + r[rng.choice(len(r), TOP_N, replace=False)].mean() - 2 * COST
        finals.append(growth * 100)
    return np.array(finals)


# ================= URUCHOMIENIE =================

print("Wczytywanie danych...")
stocks = load_folder(STOCKS_DIR)
close_d = column_table(stocks, "close").loc[DATA_START:]
open_d = column_table(stocks, "open").loc[DATA_START:]
vol_d = column_table(stocks, "vol").loc[DATA_START:]

close_w = close_d.resample(WEEK).last()
if close_w.index[-1] > close_d.index[-1]:
    close_w = close_w.iloc[:-1]                        # niedokończony tydzień
weeks = close_w.index
open_first = open_d.resample(WEEK).first().reindex(weeks)   # pierwsze otwarcie tygodnia = czwartek

tickers = list(close_d.columns)
pe_w = weekly_last(load_indicator("pe", tickers).loc[DATA_START:], weeks).reindex(columns=tickers)
pb_w = weekly_last(load_indicator("pb", tickers).loc[DATA_START:], weeks).reindex(columns=tickers)
mv_w = weekly_last(load_indicator("mv", tickers).loc[DATA_START:], weeks).reindex(columns=tickers)

turnover = (close_d * vol_d).resample(WEEK).sum().reindex(weeks)
avg_turnover = turnover.rolling(13, min_periods=13).mean()
liquid = avg_turnover.rank(axis=1, ascending=False) <= UNIVERSE_SIZE
not_tiny = mv_w.rank(axis=1, pct=True) > MIN_SIZE_PCT
universe = liquid & not_tiny

features = build_features(close_w, close_d, avg_turnover, pe_w, pb_w, mv_w)
years = list(range(FIRST_YEAR, weeks[-1].year + 1))

# Poprzeczki: równe wagi całej puli i WIG20 (kup i trzymaj, zamknięcie do zamknięcia)
test_weeks = weeks[weeks >= pd.Timestamp(f"{FIRST_YEAR}-01-01")]
ret_w = close_w.pct_change()
eq_w = universe.astype(float)
eq_w = eq_w.div(eq_w.sum(axis=1), axis=0).shift(1)
equal_ret = (eq_w * ret_w).sum(axis=1).loc[test_weeks].iloc[1:]
wig20 = load_prices(INDEX_DIR / "wig20.txt")["close"].resample(WEEK).last().reindex(weeks).ffill()
wig_ret = wig20.pct_change().loc[test_weeks].iloc[1:]
benchmarks = {"rowne_wagi": (1 + equal_ret).cumprod() * 100, "wig20": (1 + wig_ret).cumprod() * 100}

random_finals = {}
for h_name, h in HORIZONS.items():
    random_finals[h_name] = random_baseline(holding_returns(close_w, open_first, h), h,
                                            test_weeks[::h], weeks)

results = {}   # (horyzont, cechy) -> {"ziarna": DataFrame wyników okresów, "srednia": Series}
for h_name, h in HORIZONS.items():
    R_h = holding_returns(close_w, open_first, h)
    long = to_long(features, R_h, universe)
    for f_name, f_list in FEATURE_SETS.items():
        print(f"Walk-forward: {h_name}, {f_name} ({len(SEEDS)} wariantów)...")
        preds = yearly_walk_forward(long, f_list, h, years, SEEDS)
        seed_rets = pd.DataFrame({s: strategy_returns(preds[s], R_h, h, weeks) for s in SEEDS})
        ens = sum(preds[s] for s in SEEDS) / len(SEEDS)
        results[(h_name, f_name)] = {"ziarna": seed_rets, "srednia": strategy_returns(ens, R_h, h, weeks)}

# ================= WYNIKI =================

print("\n=== Ze 100 zł od 2015 roku ===")
print(f"  równe wagi (pula {UNIVERSE_SIZE}): {benchmarks['rowne_wagi'].iloc[-1]:.0f}")
print(f"  WIG20:                       {benchmarks['wig20'].iloc[-1]:.0f}")
for h_name, f in random_finals.items():
    print(f"  {h_name:8s} LOSOWE 5 spółek ({len(f)} prób): mediana {np.median(f):.0f}, "
          f"90% prób między {np.percentile(f, 5):.0f} a {np.percentile(f, 95):.0f}")
for (h_name, f_name), res in results.items():
    finals = (1 + res["ziarna"]).prod() * 100
    ens = (1 + res["srednia"]).prod() * 100
    print(f"  {h_name:8s} {f_name:12s}  średnia modeli: {ens:6.0f}   "
          f"warianty: {finals.min():.0f} / {finals.median():.0f} / {finals.max():.0f} (min/mediana/max)")

print("\n=== Średnia modeli rok po roku, % ===")
yearly = pd.DataFrame({
    f"{h}_{f}": (1 + r["srednia"]).groupby(r["srednia"].index.year).prod().sub(1).mul(100)
    for (h, f), r in results.items()
})
yearly["rowne_wagi"] = (1 + equal_ret).groupby(equal_ret.index.year).prod().sub(1).mul(100)
yearly["wig20"] = (1 + wig_ret).groupby(wig_ret.index.year).prod().sub(1).mul(100)
print(yearly.round(1).to_string())

# ================= WYKRES =================

GRAY, BLUE, ORANGE, AQUA, VIOLET = "#b4b4b4", "#257de0", "#f47230", "#00b894", "#6a4ce2"
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, h_name in zip(axes, HORIZONS):
    new = results[(h_name, "nowe_cechy")]
    old = results[(h_name, "stare_cechy")]
    for s in SEEDS:
        eq = (1 + new["ziarna"][s].dropna()).cumprod() * 100
        ax.plot(eq.index, eq, color=GRAY, linewidth=0.8, alpha=0.8)
    ax.plot([], [], color=GRAY, linewidth=0.8, label="warianty (nowe cechy)")
    for res, color, label in [(new, BLUE, "średnia modeli: nowe cechy"),
                              (old, VIOLET, "średnia modeli: stare cechy")]:
        eq = (1 + res["srednia"]).cumprod() * 100
        ax.plot(eq.index, eq, color=color, linewidth=2, label=label)
    ax.plot(benchmarks["rowne_wagi"].index, benchmarks["rowne_wagi"], color=ORANGE, linewidth=2,
            label=f"równe wagi ({UNIVERSE_SIZE} spółek)")
    ax.plot(benchmarks["wig20"].index, benchmarks["wig20"], color=AQUA, linewidth=2, label="WIG20")
    ax.set_yscale("log")
    ticks = [25, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    ax.set_yticks(ticks, labels=[str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_title(f"Trzymanie: {h_name} (czw. otwarcie → śr. zamknięcie), koszt {COST:.1%}", loc="left")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].legend(frameon=False, loc="upper left", fontsize=9)
fig.suptitle(f"Ze 100 zł od {FIRST_YEAR}: top {TOP_N} spółek", x=0.01, ha="left")
fig.tight_layout()
fig.savefig("stage5.png", dpi=110)
plt.show()
