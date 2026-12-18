"""
Gra 2: konto demo od 2025 roku, model z etapu 5 (nowe cechy, średnia 10 modeli).

Tryb wybierasz na starcie: tydzień albo miesiąc (4 tygodnie).
Handel jak u kolegi: decyzja w środę po zamknięciu, KUPNO w czwartek po otwarciu,
SPRZEDAŻ w środę po zamknięciu. Model nie widzi niczego od 2025 roku.

Postęp zapisuje się osobno dla każdego trybu, więc możesz grać w oba.
"""
import json
import pandas as pd
from pathlib import Path
from market_lib import (load_market, holding_returns, to_long, train_ensemble,
                        predict_ensemble, NEW_FEATURES)

GAME_START = "2025-01-01"
START_CASH = 1000.0
TOP_N = 5
COST = 0.001
SEEDS = list(range(10))
MODES = {"tydzien": 1, "miesiac": 4}


def prepare(h):
    print("Wczytywanie danych...")
    m = load_market()
    close_w, open_first, universe = m["close_w"], m["open_first"], m["universe"]
    long = to_long(m["features"], holding_returns(close_w, open_first, h), universe)
    print(f"Nauka {len(SEEDS)} modeli (dane do końca 2024)...")
    models, last_train = train_ensemble(long, NEW_FEATURES, h, GAME_START, SEEDS)
    print(f"Ostatni tydzień nauki: {last_train.date()}")

    weeks = close_w.index
    game_weeks = weeks[weeks >= pd.Timestamp(GAME_START)][::h]     # środy decyzji
    predictions = {}
    for d in game_weeks:
        X = long.xs(d, level="date")[NEW_FEATURES]
        predictions[d] = pd.Series(predict_ensemble(models, X), index=X.index).sort_values(ascending=False)

    # Cena kupna: czwartkowe otwarcie po środzie decyzji (gdy brak, środowe zamknięcie)
    buy_price = open_first.shift(-1).fillna(close_w)
    sell_price = close_w.ffill()
    return game_weeks, predictions, buy_price, sell_price, m["wig20"], close_w


def load_state(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"round": 0, "cash": START_CASH, "positions": [],
            "model_cash": START_CASH, "model_positions": [], "wig20_start": None}


def save_state(path, state):
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def sell_all(positions, prices, date, who):
    cash, rows = 0.0, []
    for p in positions:
        price = float(prices[p["ticker"]])
        value = p["shares"] * price * (1 - COST)
        cash += value
        rows.append({"kto": who, "kupno": p["date"], "sprzedaz": str(date.date()),
                     "spolka": p["ticker"], "wlozone": round(p["amount"], 2),
                     "cena_kupna": p["price"], "cena_sprzedazy": round(price, 4),
                     "wynik_zl": round(value - p["amount"], 2),
                     "wynik_proc": round((value / p["amount"] - 1) * 100, 2)})
    return cash, rows


def buy(allocation, prices, date):
    out = []
    for t, amount in allocation.items():
        price = float(prices[t])
        out.append({"ticker": t, "amount": amount, "shares": amount * (1 - COST) / price,
                    "price": round(price, 4), "date": str(date.date())})
    return out


def parse_allocation(text, cash, valid, proposal):
    text = text.strip().lower().replace(",", " ")
    if text == "nic":
        return {}
    if text == "auto":
        return {t: cash / TOP_N for t in proposal}
    parts = text.split()
    if len(parts) % 2:
        raise ValueError("Podaj pary: spółka kwota, np. 'lpp 300 asb 200'")
    alloc = {}
    for t, a in zip(parts[::2], parts[1::2]):
        if t not in valid:
            raise ValueError(f"'{t}' nie ma w tej rundzie w puli spółek")
        alloc[t] = alloc.get(t, 0.0) + float(a)
    if sum(alloc.values()) > cash + 1e-9:
        raise ValueError(f"Chcesz wydać {sum(alloc.values()):.2f} zł, a masz {cash:.2f} zł")
    return alloc


def play():
    mode = ""
    while mode not in MODES:
        mode = input("Tryb gry: 'tydzien' czy 'miesiac'? > ").strip().lower()
    h = MODES[mode]
    state_file, log_file = Path(f"game2_{mode}_state.json"), Path(f"game2_{mode}_log.csv")

    game_weeks, predictions, buy_price, sell_price, wig20, close_w = prepare(h)
    state = load_state(state_file)
    if state["wig20_start"] is None:
        state["wig20_start"] = float(wig20[game_weeks[0]])
    print(f"\nKomendy: 'lpp 300 asb 200' | 'auto' | 'nic' | 'koniec'")

    while state["round"] < len(game_weeks):
        d = game_weeks[state["round"]]

        if state["positions"] or state["model_positions"]:
            back, rows = sell_all(state["positions"], sell_price.loc[d], d, "ty")
            m_back, m_rows = sell_all(state["model_positions"], sell_price.loc[d], d, "model")
            state["cash"] += back
            state["model_cash"] += m_back
            state["positions"], state["model_positions"] = [], []
            pd.DataFrame(rows + m_rows).to_csv(log_file, mode="a", header=not log_file.exists(),
                                               index=False, encoding="utf-8")
            print(f"\n=== Sprzedaż w środę {d.date()} ===")
            for r in rows:
                print(f"  {r['spolka']:6s} {r['wynik_proc']:+6.2f}%  ({r['wynik_zl']:+.2f} zł)")
            print(f"  model w tej rundzie: {sum(r['wynik_zl'] for r in m_rows):+.2f} zł")

        wig = START_CASH * wig20[d] / state["wig20_start"]
        print(f"\n  Ty:     {state['cash']:9.2f} zł ({state['cash'] / START_CASH - 1:+.1%})")
        print(f"  Model:  {state['model_cash']:9.2f} zł ({state['model_cash'] / START_CASH - 1:+.1%})")
        print(f"  WIG20:  {wig:9.2f} zł ({wig / START_CASH - 1:+.1%})")

        if state["round"] == len(game_weeks) - 1 or d == close_w.index[-1]:
            print("\nKoniec danych, koniec gry!")
            save_state(state_file, state)
            break

        pred = predictions[d]
        proposal = list(pred.index[:TOP_N])
        print(f"\n=== Środa {d.date()}: propozycja modelu (kupno w czwartek rano, "
              f"sprzedaż w środę {game_weeks[state['round'] + 1].date()}) ===")
        for i, t in enumerate(proposal, 1):
            print(f"  {i}. {t:6s} przewidywana przewaga: {pred[t]:+.2%}   "
                  f"zamknięcie w środę: {close_w.loc[d, t]:.2f}")

        while True:
            text = input(f"\nMasz {state['cash']:.2f} zł. Co kupujesz? > ")
            if text.strip().lower() == "koniec":
                save_state(state_file, state)
                print("Zapisano. Uruchom ponownie, żeby grać dalej.")
                return
            try:
                alloc = parse_allocation(text, state["cash"], set(pred.index), proposal)
                break
            except ValueError as e:
                print(f"  Błąd: {e}")

        state["cash"] -= sum(alloc.values())
        state["positions"] = buy(alloc, buy_price.loc[d], d)
        state["model_positions"] = buy({t: state["model_cash"] / TOP_N for t in proposal},
                                       buy_price.loc[d], d)
        state["model_cash"] = 0.0
        state["round"] += 1
        save_state(state_file, state)


if __name__ == "__main__":
    play()
