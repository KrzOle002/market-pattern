import numpy as np
import pandas as pd
from market.backtest import decision_weeks

NAME = "Losowe spółki"
DESCRIPTION = ("Uczciwa poprzeczka: spółki z puli wybierane losowo, ten sam harmonogram i koszty. "
               "Szare linie to pojedyncze próby, główna to mediana.")
PARAMS = {"proby": 100}


def scores(market, p, progress=None):
    close = market["close_w"]
    days = decision_weeks(close.index, f"{p['start_year']}-01-01", p["h"])
    rng = np.random.default_rng(0)
    shape = (len(days), close.shape[1])
    variants = {f"próba {i}": pd.DataFrame(rng.random(shape, dtype=np.float32), days, close.columns)
                for i in range(p["proby"])}
    return {"main": None, "variants": variants}
