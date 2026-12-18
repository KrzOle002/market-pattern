"""
Gra: konto demo w przeszłości.

Model uczy się na danych do końca 2024 roku i NIE widzi 2025.
Co środę model podaje 5 spółek, a Ty rozdzielasz pieniądze, jak chcesz.
Po tygodniu (w następną środę) wszystko się sprzedaje i widzisz wynik.
Obok gra model (po 20% w jego top 5) i WIG20 (kup i trzymaj).

Postęp zapisuje się po każdej rundzie, więc można przerwać i wrócić później.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor

# ================= USTAWIENIA =================

BASE = Path("data/pl")
STOCKS_DIR = BASE / "wse stocks"
INDEX_DIR = BASE / "wse indices"

DATA_START = "2008"
GAME_START = "2025-01-01"   # model nie widzi niczego od tej daty
START_CASH = 1000.0
UNIVERSE_SIZE = 60
TOP_N = 5
COST = 0.001                # koszt każdego kupna i każdej sprzedaży (spread + poślizg)
WEEK = "W-WED"              # tydzień kończy się w środę: handel od środy do środy

STATE_FILE = Path("game_state.json")   # gdzie jesteśmy w grze
LOG_FILE = Path("game_log.csv")        # każda transakcja: Twoja i modelu


# ================= DANE (jak w stage4, tylko tydzień środowy) =================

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
        weekly = weekly.iloc[:-1]          # niedokończony tydzień
    return weekly


# ================= CECHY I MODEL =================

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


def train_model(long, feature_names, until):
    """Uczy model tylko na tygodniach, których wynik był znany przed `until`."""
    dates = long.index.get_level_values("date")
    all_dates = dates.unique().sort_values()
    last_train = all_dates[all_dates < pd.Timestamp(until)][-2]   # jego cel = tydzień przed `until`
    train = long[dates <= last_train].dropna()
    model = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=200, random_state=0,
    )
    model.fit(train[feature_names], train["target"])
    print(f"Model nauczony na {len(train)} przykładach, ostatni tydzień nauki: {last_train.date()}")
    return model


def prepare():
    print("Wczytywanie danych i nauka modelu...")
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
    model = train_model(long, feature_names, GAME_START)

    # Przewidywania na każdy tydzień gry (model jest już zamrożony, nie uczy się dalej)
    game_dates = prices.index[prices.index >= pd.Timestamp(GAME_START)]
    predictions = {}
    for d in game_dates:
        today = long.xs(d, level="date")[feature_names].dropna()
        predictions[d] = pd.Series(model.predict(today), index=today.index).sort_values(ascending=False)

    wig20 = to_weekly(load_prices(INDEX_DIR / "wig20.txt")[["close"]])["close"]
    trade_prices = prices.ffill()   # przy zawieszeniu notowań bierzemy ostatnią znaną cenę
    return game_dates, predictions, trade_prices, wig20.reindex(prices.index).ffill()


# ================= ZAPIS STANU =================

def new_state():
    return {"round": 0, "cash": START_CASH, "positions": [],
            "model_cash": START_CASH, "model_positions": [], "wig20_start": None}


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return new_state()


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def log_rows(rows):
    df = pd.DataFrame(rows)
    df.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False, encoding="utf-8")


# ================= LOGIKA GRY =================

def sell_all(positions, prices_now, sell_date, who):
    """Sprzedaje wszystkie pozycje po cenie z sell_date. Zwraca (gotówka, wiersze do logu)."""
    cash, rows = 0.0, []
    for p in positions:
        price = prices_now[p["ticker"]]
        value = p["shares"] * price * (1 - COST)
        cash += value
        rows.append({
            "kto": who, "kupno": p["date"], "sprzedaz": str(sell_date.date()),
            "spolka": p["ticker"], "wlozone": round(p["amount"], 2),
            "cena_kupna": p["price"], "cena_sprzedazy": round(price, 4),
            "wynik_zl": round(value - p["amount"], 2),
            "wynik_proc": round((value / p["amount"] - 1) * 100, 2),
        })
    return cash, rows


def buy(allocation, prices_now, date):
    """allocation: {ticker: kwota}. Zwraca listę pozycji."""
    positions = []
    for ticker, amount in allocation.items():
        price = float(prices_now[ticker])
        shares = amount * (1 - COST) / price
        positions.append({"ticker": ticker, "amount": amount, "shares": shares,
                          "price": round(price, 4), "date": str(date.date())})
    return positions


def parse_allocation(text, cash, valid, proposal):
    """
    'lpp 300 asb 200' -> {'lpp': 300, 'asb': 200}
    'auto' -> cała gotówka po równo w top 5 modelu
    'nic'  -> nic nie kupujemy w tym tygodniu
    """
    text = text.strip().lower().replace(",", " ")
    if text == "nic":
        return {}
    if text == "auto":
        return {t: cash / TOP_N for t in proposal}
    parts = text.split()
    if len(parts) % 2 != 0:
        raise ValueError("Podaj pary: spółka kwota, np. 'lpp 300 asb 200'")
    allocation = {}
    for ticker, amount in zip(parts[::2], parts[1::2]):
        if ticker not in valid:
            raise ValueError(f"'{ticker}' nie ma w tym tygodniu w puli {UNIVERSE_SIZE} spółek")
        allocation[ticker] = allocation.get(ticker, 0.0) + float(amount)
    total = sum(allocation.values())
    if total > cash + 1e-9:
        raise ValueError(f"Chcesz wydać {total:.2f} zł, a masz {cash:.2f} zł")
    return allocation


def summary(state, date, wig20):
    wig_value = START_CASH * wig20[date] / state["wig20_start"]
    print(f"\n  Twoje konto:  {state['cash']:9.2f} zł   ({state['cash'] / START_CASH - 1:+.1%})")
    print(f"  Model:        {state['model_cash']:9.2f} zł   ({state['model_cash'] / START_CASH - 1:+.1%})")
    print(f"  WIG20:        {wig_value:9.2f} zł   ({wig_value / START_CASH - 1:+.1%})")


def play():
    game_dates, predictions, trade_prices, wig20 = prepare()
    state = load_state()
    if state["wig20_start"] is None:
        state["wig20_start"] = float(wig20[game_dates[0]])

    print(f"\nKomendy: 'lpp 300 asb 200' | 'auto' (po równo w top {TOP_N}) | 'nic' | 'koniec'")

    while state["round"] < len(game_dates):
        date = game_dates[state["round"]]
        prices_now = trade_prices.loc[date]

        # 1) Sprzedaż pozycji z poprzedniego tygodnia (Twoich i modelu)
        if state["positions"] or state["model_positions"]:
            cash_back, rows = sell_all(state["positions"], prices_now, date, "ty")
            state["cash"] += cash_back
            m_back, m_rows = sell_all(state["model_positions"], prices_now, date, "model")
            state["model_cash"] += m_back
            state["positions"], state["model_positions"] = [], []
            log_rows(rows + m_rows)
            print(f"\n=== Wyniki tygodnia zakończonego {date.date()} ===")
            for r in rows:
                print(f"  {r['spolka']:6s} {r['wynik_proc']:+6.2f}%  ({r['wynik_zl']:+.2f} zł)")
            model_week = sum(r["wynik_zl"] for r in m_rows)
            print(f"  model w tym tygodniu: {model_week:+.2f} zł")

        summary(state, date, wig20)

        if state["round"] == len(game_dates) - 1:
            print("\nTo był ostatni tydzień z danymi. Koniec gry!")
            break

        # 2) Propozycja modelu na kolejny tydzień
        pred = predictions[date]
        proposal = list(pred.index[:TOP_N])
        print(f"\n=== Środa {date.date()}: propozycja modelu na tydzień do {game_dates[state['round'] + 1].date()} ===")
        for i, t in enumerate(proposal, 1):
            print(f"  {i}. {t:6s} przewidywana przewaga: {pred[t]:+.2%}   cena: {prices_now[t]:.2f}")

        # 3) Twoja decyzja
        while True:
            text = input(f"\nMasz {state['cash']:.2f} zł. Co kupujesz? > ")
            if text.strip().lower() == "koniec":
                save_state(state)
                print("Zapisano. Uruchom ponownie, żeby grać dalej.")
                return
            try:
                allocation = parse_allocation(text, state["cash"], set(pred.index), proposal)
                break
            except ValueError as e:
                print(f"  Błąd: {e}")

        state["cash"] -= sum(allocation.values())
        state["positions"] = buy(allocation, prices_now, date)

        # Model: zawsze cała gotówka po równo w swoim top 5
        model_alloc = {t: state["model_cash"] / TOP_N for t in proposal}
        state["model_cash"] = 0.0
        state["model_positions"] = buy(model_alloc, prices_now, date)

        state["round"] += 1
        save_state(state)


if __name__ == "__main__":
    play()