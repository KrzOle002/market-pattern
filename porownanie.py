"""
Portfel na papierze kontra ETF-y: ta sama kwota, te same dni, wszystko w złotówkach.

Uruchom:  python porownanie.py      (kiedy chcesz, nic nie trzeba uzupełniać ręcznie)

Decyzje dopisuje do dziennik_papier.csv monthly_picks.py. Tutaj są odtwarzane od początku:
  - transakcje po cenie otwarcia pierwszej sesji od dnia `od_dnia` (kursy z Yahoo),
  - po każdej decyzji wszystkie spółki (także ZOSTAW) wracają do równych udziałów,
  - od każdej transakcji schodzi szacowany koszt z propozycji (połowa spreadu + poślizg),
  - ETF-y kupione raz, na tej samej sesji co pierwsze akcje, i trzymane cały czas.
Wykonane ceny i kwoty są wpisywane do dziennika (kwota ujemna = sprzedaż).
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

from market.update import _get

JOURNAL_FILE = Path("dziennik_papier.csv")
CAPITAL = 500.0
DIVIDEND_TAX = 0.19
ETFS = {"ETF WIG20": ("ETFBW20TR.WA", None, 0.001),     # (symbol Yahoo, kurs waluty do PLN, koszt zakupu)
        "MSCI ACWI": ("IUSQ.DE", "EURPLN=X", 0.006)}    # w tym 0,5% przewalutowania w XTB
FILLED = ["data_wykonania", "cena_wykonania", "kwota_zl", "koszt_zl"]


def fetch(symbol, since):
    """(kursy open/close, dywidendy, splity) z Yahoo od tygodnia przed `since`."""
    start = int((since - pd.Timedelta(days=7)).timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={start}"
           f"&period2={int(time.time()) + 86400}&interval=1d&events=div,splits")
    res = json.loads(_get(url))["chart"]["result"][0]
    offset = res["meta"]["gmtoffset"]

    def days(stamps):
        return pd.to_datetime([int(s) + offset for s in stamps], unit="s").normalize()

    q = res["indicators"]["quote"][0]
    bars = pd.DataFrame({k: q[k] for k in ("open", "close")}, index=days(res["timestamp"]), dtype=float)
    bars = bars[~bars.index.duplicated(keep="last")].dropna(subset="close")
    events = res.get("events", {})
    div = list(events.get("dividends", {}).values())
    spl = list(events.get("splits", {}).values())
    return (bars,
            pd.Series([e["amount"] for e in div], index=days([e["date"] for e in div]), dtype=float),
            pd.Series([e["numerator"] / e["denominator"] for e in spl],
                      index=days([e["date"] for e in spl]), dtype=float))


def _rebalance(value, targets, costs, held):
    """Kwota na spółkę po równo tak, żeby starczyło też na koszty transakcji."""
    amount = value / len(targets)
    for _ in range(50):
        fee = sum(abs((amount if t in targets else 0.0) - held.get(t, 0.0)) * costs[t]
                  for t in set(targets) | set(held))
        amount = (value - fee) / len(targets)
    return amount


def replay(journal, get=fetch):
    """
    Odtwarza decyzje. Zwraca (wartości dzienne na zamknięciu, dziennik z wykonanymi transakcjami);
    tabela jest pusta, jeśli nie było jeszcze żadnej sesji od pierwszej decyzji.
    """
    journal = journal.copy()
    journal[FILLED] = pd.NA
    journal[FILLED] = journal[FILLED].astype(object)
    start_day = pd.Timestamp(journal["od_dnia"].min())
    stocks = {t: get(f"{t.upper()}.WA", start_day) for t in journal["spolka"].unique()}
    etfs = {}
    for name, (symbol, fx, _) in ETFS.items():
        bars = get(symbol, start_day)[0]
        if fx:
            bars = bars.mul(get(fx, start_day)[0]["close"].reindex(bars.index, method="ffill"), axis=0)
        etfs[name] = bars

    sessions = etfs["ETF WIG20"].index                  # kalendarz GPW: płynny ETF + spółki
    for bars, _, _ in stocks.values():
        sessions = sessions.union(bars.index)
    sessions = sessions[sessions >= start_day]
    if sessions.empty:
        return pd.DataFrame(), journal

    def align(bars):
        close = bars["close"].reindex(bars.index.union(sessions)).ffill()
        # bez otwarcia (brak handlu): ostatnie znane zamknięcie
        opening = bars["open"].reindex(close.index).fillna(close.shift())
        return opening.reindex(sessions), close.reindex(sessions)

    prices = {t: align(bars) for t, (bars, _, _) in stocks.items()}
    etf_prices = {n: align(bars) for n, bars in etfs.items()}
    execution = {}
    for decision, rows in journal.groupby("data_decyzji"):
        later = sessions[sessions >= pd.Timestamp(rows["od_dnia"].iloc[0])]
        if len(later):
            execution[later[0]] = rows

    shares, cash, table = {}, CAPITAL, []
    units = {n: CAPITAL * (1 - ETFS[n][2]) / etf_prices[n][0].iloc[0] for n in ETFS}
    for day in sessions:
        for t, n in shares.items():                     # Yahoo koryguje kursy o splity wstecz
            div = stocks[t][1]
            cash += n * div[div.index == day].sum() * (1 - DIVIDEND_TAX)
        if day in execution:
            rows = execution[day]
            price = {t: prices[t][0][day] for t in set(rows["spolka"]) | set(shares)}
            missing = [t for t, p in price.items() if pd.isna(p)]
            if missing:
                raise ValueError(f"Brak kursu na {day.date()} dla: {', '.join(missing)}")
            costs = dict(zip(rows["spolka"], rows["szac_koszt_transakcji_proc"].astype(float) / 100))
            targets = list(rows.loc[rows["akcja"] != "SPRZEDAJ", "spolka"])
            held = {t: n * price[t] for t, n in shares.items()}
            unknown = set(held) - set(costs)
            if unknown:
                raise ValueError(f"Decyzja nie mówi, co zrobić z: {', '.join(unknown)}")
            amount = _rebalance(cash + sum(held.values()), targets, costs, held)
            cash = 0.0
            for i, t in rows["spolka"].items():
                delta = (amount if t in targets else 0.0) - held.get(t, 0.0)
                splits = stocks[t][2]
                real_price = price[t] * splits[splits.index > day].prod()
                journal.loc[i, FILLED] = [str(day.date()), round(real_price, 4), round(delta, 2),
                                          round(abs(delta) * costs[t], 2)]
            shares = {t: amount / price[t] for t in targets}
        table.append({"Strategia": cash + sum(n * prices[t][1][day] for t, n in shares.items()),
                      **{n: u * etf_prices[n][1][day] for n, u in units.items()}})
    return pd.DataFrame(table, index=sessions), journal


def main():
    if not JOURNAL_FILE.exists():
        sys.exit("Brak decyzji. Najpierw uruchom monthly_picks.py i zatwierdź propozycję.")
    table, journal = replay(pd.read_csv(JOURNAL_FILE))
    if table.empty:
        sys.exit(f"Zakup nastąpi po otwarciu pierwszej sesji od {journal['od_dnia'].min()}. Uruchom ponownie potem.")
    journal.to_csv(JOURNAL_FILE, index=False, encoding="utf-8")

    peak = table.cummax().clip(lower=CAPITAL)
    result = pd.DataFrame({"wartosc_zl": table.iloc[-1].round(2),
                           "zysk_proc": ((table.iloc[-1] / CAPITAL - 1) * 100).round(2),
                           "najwiekszy_spadek_proc": ((table / peak - 1).min() * 100).round(2)})
    print(f"\n{table.index[0].date()} -> {table.index[-1].date()}, start: {CAPITAL:.0f} zł\n")
    print(result.to_string())
    print()
    for name in ETFS:
        diff = result.loc["Strategia", "zysk_proc"] - result.loc[name, "zysk_proc"]
        print(f"Strategia minus {name}: {diff:+.2f} pkt proc.")
    waiting = journal.loc[journal["data_wykonania"].isna(), "od_dnia"]
    if len(waiting):
        print(f"\nOstatnia decyzja czeka na sesję od {waiting.iloc[0]}.")


if __name__ == "__main__":
    main()
