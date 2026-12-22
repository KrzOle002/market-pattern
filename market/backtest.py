"""
Jeden silnik symulacji dla wszystkich scenariuszy.

Scenariusz daje ocenę (tydzień x spółka). Co h tygodni w środę kupujemy top_n spółek
z puli z najwyższą oceną (czwartek, otwarcie) i trzymamy h tygodni (sprzedaż w środę, zamknięcie).
Za każdym razem sprzedajemy wszystko i kupujemy od nowa: 2 transakcje na okres.
"""
from dataclasses import dataclass

import pandas as pd


def holding_returns(close_w, open_first, h):
    """Kupno w czwartek po otwarciu, sprzedaż w środę po zamknięciu, h tygodni później."""
    return close_w.shift(-h) / open_first.shift(-1) - 1


def decision_weeks(weeks, start, h):
    """Środy decyzji: od `start` co h tygodni, tylko te, których okres już się skończył."""
    usable = weeks[:len(weeks) - h]
    return usable[usable >= pd.Timestamp(start)][::h]


def _top_mask(score, universe, days, top_n):
    s = score.reindex(index=days, columns=universe.columns).where(universe.loc[days])
    return s.rank(axis=1, ascending=False, method="first") <= top_n


@dataclass(frozen=True)
class Costs:
    """
    Koszty jak w XTB (konto zwykłe, akcje GPW).
      spread       spread + poślizg na każdej transakcji (tego broker nie znosi), ułamek
      commission   prowizja od obrotu powyżej darmowego limitu, ułamek
      free_limit   miesięczny obrót bez prowizji, zł (XTB: 100 000 EUR)
      min_fee      minimalna prowizja za zlecenie powyżej limitu, zł
      capital      kapitał startowy, zł (od niego zależy, czy przekroczysz limit)
    """
    spread: float = 0.001
    commission: float = 0.002
    free_limit: float = 430_000.0
    min_fee: float = 43.0
    capital: float = 10_000.0


def _net_returns(gross, buy_days, sell_days, n, costs):
    """Przelicza zwroty brutto na netto: konto w zł, obrót liczony w miesiącach kalendarzowych."""
    turnover = {}                                   # miesiąc -> obrót zł

    def pay(value, day, orders):
        month = (day.year, day.month)
        fee = 0.0
        for _ in range(orders):
            amount = value / orders
            used = turnover.get(month, 0.0)
            excess = min(amount, max(0.0, used + amount - costs.free_limit))
            if excess > 0:
                fee += max(costs.commission * excess, costs.min_fee)
            turnover[month] = used + amount
        return value * (1 - costs.spread) - fee

    value, out = costs.capital, []
    for g, b, s, k in zip(gross, buy_days, sell_days, n):
        start = value
        value = pay(value, b, k) * (1 + g)          # kupno w czwartek po środzie decyzji
        value = pay(value, s, k)                    # sprzedaż w środę po h tygodniach
        out.append(value / start - 1)
    return out


def run_strategy(score, market, h, top_n, costs, start):
    """Zwroty okresów po kosztach; indeks = środa sprzedaży."""
    weeks = market["close_w"].index
    R = holding_returns(market["close_w"], market["open_first"], h)
    days = decision_weeks(weeks, start, h)
    mask = _top_mask(score, market["universe"], days, top_n)
    n = mask.sum(axis=1)
    gross = (R.loc[days].where(mask).fillna(0.0).sum(axis=1) / n)[n > 0]
    sell = weeks[weeks.get_indexer(gross.index) + h]
    buy = gross.index + pd.Timedelta(days=1)
    return pd.Series(_net_returns(gross.to_numpy(), buy, sell, n[n > 0].to_numpy(), costs), index=sell)


def picks(score, market, h, top_n, start):
    """
    Szczegóły każdego okresu: kupno, sprzedaż i spółki z ich zwrotami (bez kosztów).
    Do pokazu krok po kroku.
    """
    weeks = market["close_w"].index
    R = holding_returns(market["close_w"], market["open_first"], h)
    days = decision_weeks(weeks, start, h)
    mask = _top_mask(score, market["universe"], days, top_n)
    rows = []
    for d in days:
        chosen = mask.columns[mask.loc[d].to_numpy()]
        if len(chosen) == 0:
            continue
        sell = weeks[weeks.get_loc(d) + h]
        rows.append({"kupno": d, "sprzedaz": sell,
                     "spolki": R.loc[d, chosen].fillna(0.0).sort_values(ascending=False)})
    return rows


def equity(returns):
    """Wartość konta ze 100 zł po każdym okresie."""
    return (1 + returns).cumprod() * 100


def benchmarks(market, start, h):
    """
    Poprzeczki od pierwszej środy decyzji:
      równe wagi całej puli (co tydzień, zamknięcie do zamknięcia, bez kosztów),
      WIG20 kup i trzymaj.
    """
    weeks = market["close_w"].index
    first = decision_weeks(weeks, start, h)[0]
    ret_w = market["close_w"].pct_change()
    w = market["universe"].astype(float)
    w = w.div(w.sum(axis=1), axis=0).shift(1)
    equal = (w * ret_w).sum(axis=1).loc[first:].iloc[1:]
    wig = market["wig20"].pct_change().loc[first:].iloc[1:]
    return {"równe wagi": with_start(equity(equal), first),
            "WIG20": with_start(equity(wig), first)}


def with_start(eq, first, value=100.0):
    """Dokleja punkt startowy (100 zł) w dniu pierwszej decyzji."""
    return pd.concat([pd.Series([value], index=[first]), eq])


def yearly(eq):
    """Wynik rok po roku z krzywej wartości konta, %."""
    year_end = eq.groupby(eq.index.year).last()
    return year_end.pct_change().fillna(year_end.iloc[0] / eq.iloc[0] - 1).mul(100)


def summary(eq):
    """Najważniejsze liczby krzywej wartości konta."""
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"koniec (ze 100 zł)": eq.iloc[-1],
            "średnio rocznie %": ((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) * 100,
            "największy spadek %": (eq / eq.cummax() - 1).min() * 100}
