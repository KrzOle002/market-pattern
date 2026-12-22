"""
Scenariusze: każdy plik w tym folderze to jedna strategia wyboru spółek.

Plik scenariusza ma:
  NAME          nazwa w menu
  DESCRIPTION   krótki opis (markdown)
  PARAMS        własne parametry z wartościami domyślnymi:
                int/float -> pole liczbowe, bool -> checkbox, list -> lista wyboru (1. = domyślna)
  scores(market, p, progress) -> {"main": ocena albo None, "variants": {nazwa: ocena}}
                ocena = tabela (tydzień x spółka), im wyżej, tym chętniej kupujemy.
                p zawiera PARAMS oraz wspólne: start_year, h, top_n
                i koszty (pola market.backtest.Costs: spread, commission, free_limit, min_fee, capital).
                Gdy main = None, główną linią jest mediana wariantów.

Nowy scenariusz = nowy plik; aplikacja znajdzie go sama.
"""
import importlib
import pkgutil

import pandas as pd
from market import backtest as bt


def load_all():
    mods = (importlib.import_module(f"{__name__}.{m.name}") for m in pkgutil.iter_modules(__path__))
    return {m.NAME: m for m in mods}


def run(module, market, p, progress=None):
    """
    Liczy scenariusz silnikiem z market.backtest. Zwraca:
      equity    główna linia (wartość konta ze 100 zł)
      returns   zwroty okresów głównej linii (None, gdy to mediana wariantów)
      variants  {nazwa: wartość konta} pojedynczych wariantów
      picks     szczegóły okresów głównej linii (None, gdy to mediana)
    """
    out = module.scores(market, p, progress)
    start = f"{p['start_year']}-01-01"
    first = bt.decision_weeks(market["close_w"].index, start, p["h"])[0]

    costs = bt.Costs(**{f: p[f] for f in bt.Costs.__dataclass_fields__})

    def curve(score):
        r = bt.run_strategy(score, market, p["h"], p["top_n"], costs, start)
        return r, bt.with_start(bt.equity(r), first)

    variants = {name: curve(s)[1] for name, s in out["variants"].items()}
    if out["main"] is None:
        return {"equity": pd.concat(variants, axis=1).median(axis=1), "returns": None,
                "variants": variants, "picks": None}
    returns, eq = curve(out["main"])
    return {"equity": eq, "returns": returns, "variants": variants,
            "picks": bt.picks(out["main"], market, p["h"], p["top_n"], start)}
