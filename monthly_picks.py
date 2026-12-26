"""
Comiesięczne propozycje do portfela na papierze.

KIEDY: w środę wieczorem (po zamknięciu sesji i aktualizacji danych na stooq)
       albo w czwartek przed otwarciem sesji. Co 4 tygodnie.
CO ROBI:
  1. uczy 10 modeli na całej znanej historii (to samo co w testach z etapu 6),
  2. przewiduje, które spółki z puli 150 wypadną lepiej od innych w ciągu 4 tygodni,
  3. stosuje zasadę "trudniej wejść, łatwiej zostać": spółki z twojego portfela zostają,
     jeśli są w top 15; brakujące miejsca do 5 uzupełnia najlepszymi nowymi,
  4. wypisuje: co zostawić, co sprzedać, co kupić (każda pozycja 20% portfela),
  5. zapisuje propozycję do pliku i (po potwierdzeniu) aktualizuje portfel i dziennik.

PLIKI (tworzą się same obok skryptu):
  portfel.json         - co aktualnie masz (lista spółek), aktualizowany po potwierdzeniu
  propozycje/          - propozycja z każdego miesiąca (CSV)
  dziennik_papier.csv  - zatwierdzone decyzje; ceny i kwoty uzupełnia sam porownanie.py
"""
import json
from datetime import date, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from market_lib import (load_market, holding_returns, to_long, make_model,
                        predict_ensemble, trade_cost, NEW_FEATURES)

H = 4
TOP_N = 5
KEEP_RANK = 15
SEEDS = list(range(10))
FUNDAMENTAL_LAG = 13        # ostrożnie: fundamenty opóźnione o kwartał

PORTFOLIO_FILE = Path("portfel.json")
JOURNAL_FILE = Path("dziennik_papier.csv")
PICKS_DIR = Path("propozycje")


def load_portfolio():
    if PORTFOLIO_FILE.exists():
        return json.loads(PORTFOLIO_FILE.read_text(encoding="utf-8"))
    return {"spolki": [], "data_decyzji": None}


def first_execution_day(decision, now):
    """Najwcześniejszy dzień zakupu: po dniu decyzji i nigdy wstecz (od 9:00 trwa już sesja)."""
    today = pd.Timestamp(now).normalize()
    possible = today if now.hour < 9 else today + pd.Timedelta(days=1)
    return max(possible, decision + pd.Timedelta(days=1))


def save_decision(table, decision, next_decision, now):
    """Zapisuje zatwierdzoną propozycję: portfel.json i wiersze w dzienniku. Zwraca najwcześniejszy dzień zakupu."""
    start = first_execution_day(decision, now)
    journal = table.copy()
    journal.insert(0, "data_decyzji", str(decision.date()))
    journal.insert(1, "od_dnia", str(start.date()))
    if JOURNAL_FILE.exists():
        journal = pd.concat([pd.read_csv(JOURNAL_FILE), journal], ignore_index=True)
    journal.to_csv(JOURNAL_FILE, index=False, encoding="utf-8")
    held = table.loc[table["akcja"] != "SPRZEDAJ", "spolka"].tolist()
    PORTFOLIO_FILE.write_text(json.dumps({"spolki": held, "data_decyzji": str(decision.date()),
                                          "nastepna_decyzja": str(next_decision.date())},
                                         indent=2, ensure_ascii=False), encoding="utf-8")
    return start


def main():
    print("Wczytywanie danych...")
    m = load_market(fundamental_lag=FUNDAMENTAL_LAG)
    close_w, open_first, universe, f = m["close_w"], m["open_first"], m["universe"], m["features"]
    last_day = m["last_day"]
    d = close_w.index[-1]                       # ostatni pełny tydzień (etykieta: środa)

    # --- Kontrola danych ---
    print(f"Ostatnia sesja w danych: {last_day.date()} ({['pon', 'wt', 'śr', 'czw', 'pt', 'sob', 'nd'][last_day.weekday()]})")
    if (pd.Timestamp(date.today()) - last_day).days > 3:
        print("UWAGA: dane mają więcej niż 3 dni. Ściągnij świeżą paczkę ze stooq przed decyzją!")
    if last_day.weekday() != 2:
        print("UWAGA: ostatnia sesja to nie środa. Decyzja powinna zapadać na danych ze środy "
              "(albo z ostatniej sesji przed środą, jeśli w środę nie było handlu).")

    # --- Model: nauka na wszystkim, czego wynik (4 tygodnie później) jest już znany ---
    long = to_long(f, holding_returns(close_w, open_first, H), universe)
    train = long[long["target"].notna()]
    print(f"Nauka {len(SEEDS)} modeli na {len(train)} przykładach "
          f"(ostatni tydzień nauki: {train.index.get_level_values('date').max().date()})...")
    models = [make_model(s).fit(train[NEW_FEATURES], train["target"]) for s in SEEDS]

    X = long.xs(d, level="date")[NEW_FEATURES]
    pred = pd.Series(predict_ensemble(models, X), index=X.index).sort_values(ascending=False)
    ranks = pd.Series(range(1, len(pred) + 1), index=pred.index)

    # --- Bufor: co zostaje, co sprzedać, co kupić ---
    portfolio = load_portfolio()
    held = portfolio["spolki"]
    keep = [t for t in held if t in ranks.index and ranks[t] <= KEEP_RANK]
    sell = [t for t in held if t not in keep]
    buy = [t for t in pred.index if t not in keep][: TOP_N - len(keep)]

    turnover = np.exp(f["turnover"].loc[d])                  # średni tygodniowy obrót (zł)
    costs = trade_cost(turnover.to_frame().T.fillna(0)).iloc[0]

    rows = []
    for action, tickers in [("ZOSTAW", keep), ("SPRZEDAJ", sell), ("KUP", buy)]:
        for t in tickers:
            rows.append({
                "akcja": action, "spolka": t,
                "miejsce": int(ranks[t]) if t in ranks.index else None,
                "przewidywana_przewaga_4tyg": round(float(pred[t]) * 100, 2) if t in pred.index else None,
                "zamkniecie_sroda": round(float(close_w.loc[d, t]), 2) if t in close_w.columns else None,
                "obrot_dzienny_mln_zl": round(float(turnover[t]) / 5 / 1e6, 2) if t in turnover.index and pd.notna(turnover[t]) else None,
                "szac_koszt_transakcji_proc": round(float(costs[t]) * 100, 1) if t in costs.index else None,
            })
    table = pd.DataFrame(rows)
    table["miejsce"] = table["miejsce"].astype("Int64")      # liczby całkowite zamiast 5.0

    next_decision = d + pd.Timedelta(weeks=H)
    print(f"\n=== Propozycja na podstawie danych z tygodnia kończącego się {d.date()} ===")
    print(f"Pula: {int(universe.loc[d].sum())} spółek, portfel: {TOP_N} pozycji po {1 / TOP_N:.0%}\n")
    print(table.to_string(index=False))
    print("\nPo zatwierdzeniu:")
    print("  - transakcje policzą się same po cenie otwarcia najbliższej sesji,")
    print(f"  - każda pozycja (także ZOSTAW) wraca do {1 / TOP_N:.0%} wartości portfela,")
    print("  - wynik kontra ETF-y pokaże: python porownanie.py,")
    print(f"  - następna decyzja: środa {next_decision.date()} "
          f"(jeśli to dzień bez sesji, użyj ostatniej sesji przed nim).")
    print("\nPełny ranking top 15 (dla ciekawości):")
    print(", ".join(f"{i}. {t} ({pred[t] * 100:+.1f}%)" for i, t in enumerate(pred.index[:15], 1)))

    if portfolio["data_decyzji"] == str(d.date()):
        print(f"\nDecyzja z {d.date()} jest już zapisana. Nic nie zmieniono.")
        return

    PICKS_DIR.mkdir(exist_ok=True)
    out = PICKS_DIR / f"propozycja_{d.date()}.csv"
    table.to_csv(out, index=False, encoding="utf-8")
    print(f"\nZapisano: {out}")

    answer = input("\nZatwierdzić tę propozycję w portfelu na papierze? (t/n) > ")
    if answer.strip().lower() != "t":
        print("Nic nie zmieniono w portfelu ani w dzienniku.")
        return
    start = save_decision(table, d, next_decision, datetime.now())
    print(f"Zapisano portfel ({PORTFOLIO_FILE}) i dziennik ({JOURNAL_FILE}). "
          f"Zakup po otwarciu pierwszej sesji od {start.date()}.")


if __name__ == "__main__":
    main()
