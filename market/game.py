"""
Gra: konto demo od 2025 roku kontra model (średnia 10 modeli, nowe cechy) i WIG20.

Decyzja w środę po zamknięciu, KUPNO w czwartek po otwarciu, SPRZEDAŻ w środę po zamknięciu
po 1 tygodniu albo 4 tygodniach. Model nie widzi niczego od GAME_START.
Stan zapisuje się w saves/, osobno dla każdego trybu.
"""
import json
import pandas as pd
from pathlib import Path

from market.backtest import holding_returns
from market.data import ROOT, load_market
from market.model import NEW_FEATURES, predict_ensemble, to_long, train_ensemble

GAME_START = "2025-01-01"
START_CASH = 1000.0
TOP_N = 5
SPREAD = 0.001       # spread + poślizg; prowizji XTB brak (1000 zł nie przekroczy limitu obrotu)
SEEDS = list(range(10))
MODES = {"tydzien": 1, "miesiac": 4}
SAVES = ROOT / "saves"


def prepare(h):
    """Uczy modele na danych sprzed GAME_START i liczy ich przewidywania na każdą rundę."""
    m = load_market()
    close_w, open_first = m["close_w"], m["open_first"]
    long = to_long(m["features"], holding_returns(close_w, open_first, h), m["universe"])
    models, _ = train_ensemble(long, NEW_FEATURES, h, GAME_START, SEEDS)
    weeks = close_w.index
    rounds = weeks[weeks >= pd.Timestamp(GAME_START)][::h]          # środy decyzji
    predictions = {}
    for d in rounds:
        X = long.xs(d, level="date")[NEW_FEATURES]
        predictions[d] = pd.Series(predict_ensemble(models, X), index=X.index).sort_values(ascending=False)
    return {"rounds": rounds, "predictions": predictions, "close_w": close_w, "wig20": m["wig20"],
            # kupno: czwartkowe otwarcie po środzie decyzji (gdy brak, środowe zamknięcie)
            "buy_price": open_first.shift(-1).fillna(close_w), "sell_price": close_w.ffill()}


def paths(mode):
    return SAVES / f"gra_{mode}_state.json", SAVES / f"gra_{mode}_log.csv"


def load_state(mode):
    path = paths(mode)[0]
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
    else:
        state = {"round": 0, "cash": START_CASH, "positions": [],
                 "model_cash": START_CASH, "model_positions": [], "wig20_start": None}
    state.setdefault("history", [])
    return state


def save_state(mode, state):
    SAVES.mkdir(exist_ok=True)
    paths(mode)[0].write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def reset(mode):
    for p in paths(mode):
        p.unlink(missing_ok=True)


def read_log(mode):
    path = paths(mode)[1]
    return pd.read_csv(path, encoding="utf-8") if path.exists() else pd.DataFrame()


def _sell_all(positions, prices, date, who):
    cash, rows = 0.0, []
    for p in positions:
        price = float(prices[p["ticker"]])
        value = p["shares"] * price * (1 - SPREAD)
        cash += value
        rows.append({"kto": who, "kupno": p["date"], "sprzedaz": str(date.date()),
                     "spolka": p["ticker"], "wlozone": round(p["amount"], 2),
                     "cena_kupna": p["price"], "cena_sprzedazy": round(price, 4),
                     "wynik_zl": round(value - p["amount"], 2),
                     "wynik_proc": round((value / p["amount"] - 1) * 100, 2)})
    return cash, rows


def _buy(allocation, prices, date):
    out = []
    for t, amount in allocation.items():
        price = float(prices[t])
        out.append({"ticker": t, "amount": amount, "shares": amount * (1 - SPREAD) / price,
                    "price": round(price, 4), "date": str(date.date())})
    return out


def wig_value(state, game, d):
    return START_CASH * float(game["wig20"][d]) / state["wig20_start"]


def settle(mode, state, game):
    """
    Początek rundy: sprzedaje pozycje kupione w poprzedniej i dopisuje punkt do historii.
    Zwraca wiersze transakcji (puste, gdy nie było czego sprzedać).
    """
    d = game["rounds"][state["round"]]
    if state["wig20_start"] is None:
        state["wig20_start"] = float(game["wig20"][game["rounds"][0]])
    rows = []
    if state["positions"] or state["model_positions"]:
        back, rows = _sell_all(state["positions"], game["sell_price"].loc[d], d, "ty")
        m_back, m_rows = _sell_all(state["model_positions"], game["sell_price"].loc[d], d, "model")
        rows += m_rows
        state["cash"] += back
        state["model_cash"] += m_back
        state["positions"], state["model_positions"] = [], []
        log = paths(mode)[1]
        pd.DataFrame(rows).to_csv(log, mode="a", header=not log.exists(), index=False, encoding="utf-8")
    if not state["history"] or state["history"][-1]["data"] != str(d.date()):
        state["history"].append({"data": str(d.date()), "Ty": state["cash"],
                                 "Model": state["model_cash"], "WIG20": wig_value(state, game, d)})
    save_state(mode, state)
    return rows


def is_over(state, game):
    r = state["round"]
    return r >= len(game["rounds"]) - 1 or game["rounds"][r] == game["close_w"].index[-1]


def proposal(state, game):
    return list(game["predictions"][game["rounds"][state["round"]]].index[:TOP_N])


def place(mode, state, game, allocation):
    """Kupuje Twoje pozycje i model (cała gotówka po równo w jego top 5), przechodzi do następnej rundy."""
    d = game["rounds"][state["round"]]
    valid = set(game["predictions"][d].index)
    bad = [t for t in allocation if t not in valid]
    if bad:
        raise ValueError(f"Poza pulą w tej rundzie: {', '.join(bad)}")
    allocation = {t: a for t, a in allocation.items() if a > 0}
    total = sum(allocation.values())
    if total > state["cash"] + 1e-9:
        raise ValueError(f"Chcesz wydać {total:.2f} zł, a masz {state['cash']:.2f} zł")
    prices = game["buy_price"].loc[d]
    state["cash"] -= total
    state["positions"] = _buy(allocation, prices, d)
    state["model_positions"] = _buy({t: state["model_cash"] / TOP_N for t in proposal(state, game)},
                                    prices, d)
    state["model_cash"] = 0.0
    state["round"] += 1
    save_state(mode, state)
