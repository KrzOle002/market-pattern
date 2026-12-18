import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor

# ================= USTAWIENIA =================

BASE = Path("data/pl")                 # folder z rozpakowaną paczką stooq
STOCKS_DIR = BASE / "wse stocks"
INDEX_DIR = BASE / "wse indices"

DATA_START = "2008"     # od kiedy liczymy cechy (model potrzebuje historii do nauki)
TEST_START = "2015"     # od kiedy symulujemy handel (wcześniej model tylko się uczy)
UNIVERSE_SIZE = 60      # ile najpłynniejszych spółek bierzemy pod uwagę w każdym tygodniu
TOP_N = 5               # ile spółek kupujemy co tydzień
RETRAIN_EVERY = 13      # co ile tygodni model uczy się od nowa (13 = co kwartał)
COST = 0.001            # koszt jednej transakcji: spread + poślizg (prowizja w XTB = 0)


# ================= WARSTWA DANYCH =================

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
    """Ze słownika tabel robi jedną tabelę: wiersz = dzień, kolumna = spółka."""
    return pd.concat({t: df[column] for t, df in data.items()}, axis=1, sort=True)


def to_weekly(table):
    """Ceny dzienne -> piątkowe, bez niedokończonego bieżącego tygodnia."""
    weekly = table.resample("W-FRI").last()
    if weekly.index[-1] > table.index[-1]:
        weekly = weekly.iloc[:-1]
    return weekly


def weekly_turnover(close, vol, weeks_index, lookback_weeks=13):
    """Średni tygodniowy obrót (cena * wolumen) z ostatnich lookback_weeks tygodni."""
    turnover = (close * vol).resample("W-FRI").sum()
    avg = turnover.rolling(lookback_weeks, min_periods=lookback_weeks).mean()
    return avg.reindex(weeks_index)


def liquid_universe(avg_turnover, n):
    """Dla każdego tygodnia True dla n spółek z największym obrotem (tylko dane z przeszłości)."""
    return avg_turnover.rank(axis=1, ascending=False) <= n


# ================= SYMULATOR =================

def backtest(weekly_returns, weights, cost):
    """Tygodniowe zwroty strategii PO kosztach. Wagi z piątku T działają w tygodniu T+1."""
    weights = weights.shift(1)
    gross = (weights * weekly_returns).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1)
    return gross - turnover * cost


def equal_weights(universe):
    """Wszystkie spółki z puli po równo (poprzeczka do pobicia)."""
    w = universe.astype(float)
    return w.div(w.sum(axis=1), axis=0).fillna(0.0)


# ================= CECHY DLA MODELU =================

def build_features(prices, avg_turnover, market):
    """
    Każda cecha to tabela: wiersz = tydzień, kolumna = spółka.
    Wszystko liczone z danych DO piątku włącznie (bez przyszłości).
    """
    ret = prices.pct_change()
    features = {
        "ret_1": prices.pct_change(1),                           # zwrot z tygodnia
        "ret_4": prices.pct_change(4),                           # z miesiąca
        "ret_13": prices.pct_change(13),                         # z kwartału
        "ret_26": prices.pct_change(26),                         # z pół roku
        "vol_13": ret.rolling(13).std(),                         # zmienność
        "dist_high_52": prices / prices.rolling(52).max() - 1,   # ile pod rocznym szczytem
        "turnover": np.log(avg_turnover.where(avg_turnover > 0)),  # wielkość / płynność
    }
    # Zwrot spółki względem rynku w ostatnim tygodniu i miesiącu
    market_ret_1 = market.pct_change(1)
    market_ret_4 = market.pct_change(4)
    features["rel_1"] = features["ret_1"].sub(market_ret_1, axis=0)
    features["rel_4"] = features["ret_4"].sub(market_ret_4, axis=0)
    return features


def build_target(prices):
    """
    Cel: zwrot w NASTĘPNYM tygodniu minus średni zwrot wszystkich spółek w tym tygodniu.
    Model ma przewidzieć, która spółka wypadnie LEPIEJ od innych, a nie czy cały rynek wzrośnie.
    """
    next_ret = prices.pct_change().shift(-1)
    return next_ret.sub(next_ret.mean(axis=1), axis=0)


def to_long(features, target, universe):
    """
    Tabele (tydzień x spółka) -> jedna długa tabela: wiersz = (tydzień, spółka).
    Cechy zamieniamy na pozycję w rankingu danego tygodnia (0 = najniższa, 1 = najwyższa),
    żeby model porównywał spółki między sobą, a nie surowe liczby z różnych lat.
    """
    columns = {}
    for name, table in features.items():
        columns[name] = table.where(universe).rank(axis=1, pct=True).stack()
    long = pd.DataFrame(columns)
    long["target"] = target.where(universe).stack()
    long.index.names = ["date", "ticker"]
    # zostają tylko spółki z puli (reszta ma same puste cechy)
    return long.dropna(subset=list(features.keys()), how="all")


# ================= MODEL I WALK-FORWARD =================

def make_model():
    return HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=200,   # duże liście = model nie zapamiętuje pojedynczych przypadków
        random_state=0,
    )


def walk_forward_predictions(long, feature_names, test_start, retrain_every):
    """
    Tydzień po tygodniu, od test_start:
      - model uczy się TYLKO na tygodniach, których cel (następny tydzień) jest już znany,
      - przewiduje bieżący tydzień,
      - co retrain_every tygodni uczy się od nowa na wszystkim, co już wie.
    Zwraca przewidywania: wiersz = tydzień, kolumna = spółka.
    """
    dates = long.index.get_level_values("date").unique().sort_values()
    test_dates = dates[dates >= pd.Timestamp(test_start)]

    predictions = {}
    model = None
    for i, date in enumerate(test_dates):
        if i % retrain_every == 0:
            # W piątek `date` znamy cele tylko dla tygodni WCZEŚNIEJSZYCH niż `date`
            train = long[long.index.get_level_values("date") < date].dropna()
            model = make_model()
            model.fit(train[feature_names], train["target"])
            print(f"  model nauczony na danych do {date.date()} ({len(train)} przykładów)")

        today = long.xs(date, level="date")[feature_names].dropna()
        if len(today) > 0:
            predictions[date] = pd.Series(model.predict(today), index=today.index)

    return pd.DataFrame(predictions).T


def top_n_weights(predictions, top_n):
    """Co tydzień kupujemy top_n spółek z najwyższym przewidywaniem, po równo."""
    rank = predictions.rank(axis=1, ascending=False)
    return (rank <= top_n).astype(float) / top_n


# ================= URUCHOMIENIE =================

print("Wczytywanie danych...")
stocks_data = load_folder(STOCKS_DIR)
close = column_table(stocks_data, "close").loc[DATA_START:]
vol = column_table(stocks_data, "vol").loc[DATA_START:]

prices = to_weekly(close)
avg_turnover = weekly_turnover(close, vol, prices.index)
universe = liquid_universe(avg_turnover, UNIVERSE_SIZE)
market = to_weekly(load_prices(INDEX_DIR / "wig.txt")[["close"]])["close"].reindex(prices.index)
wig20 = to_weekly(load_prices(INDEX_DIR / "wig20.txt")[["close"]])["close"].reindex(prices.index)

print("Liczenie cech...")
features = build_features(prices, avg_turnover, market)
target = build_target(prices)
long = to_long(features, target, universe)
feature_names = list(features.keys())
print(f"Tabela dla modelu: {len(long)} wierszy, cechy: {feature_names}")

print("Walk-forward (to chwilę potrwa)...")
predictions = walk_forward_predictions(long, feature_names, TEST_START, RETRAIN_EVERY)

# ---- Symulacja ----
weekly_returns = prices.pct_change()
test_index = predictions.index
model_weights = top_n_weights(predictions, TOP_N).reindex(columns=prices.columns, fill_value=0.0)

results = pd.DataFrame({
    f"model_top{TOP_N}": backtest(weekly_returns.loc[test_index], model_weights, COST),
    "rowne_wagi": backtest(weekly_returns.loc[test_index], equal_weights(universe.loc[test_index]), COST),
    "wig20": wig20.pct_change().loc[test_index],
}).iloc[1:]   # pierwszy tydzień: jeszcze nic nie trzymamy

equity = (1 + results).cumprod() * 100
print("\n=== ile jest ze 100 zł na koniec ===")
print(equity.iloc[-1].round(1))

# Czy model w ogóle coś widzi? Korelacja przewidywań z tym, co się naprawdę stało, tydzień po tygodniu.
actual = target.loc[test_index]
ic = predictions.corrwith(actual, axis=1, method="spearman")
print(f"\nŚrednia korelacja przewidywań z rzeczywistością (IC): {ic.mean():.3f}")
print(f"Odsetek tygodni z dodatnią korelacją: {(ic > 0).mean():.0%}")

# ---- Propozycja na NASTĘPNY tydzień (ostatni piątek w danych) ----
last_date = predictions.index[-1]
last_pred = predictions.loc[last_date].dropna().sort_values(ascending=False)
print(f"\n=== Propozycja modelu na tydzień po {last_date.date()} ===")
for ticker, score in last_pred.head(TOP_N).items():
    print(f"  {ticker:6s}  waga {1 / TOP_N:.0%}   przewidywana przewaga nad średnią: {score:+.2%}")

equity.plot(logy=True, title=f"Model ML: top {TOP_N} z {UNIVERSE_SIZE} spółek, koszt {COST:.1%}")
plt.show()