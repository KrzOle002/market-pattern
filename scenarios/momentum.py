NAME = "Momentum"
DESCRIPTION = "Kupujemy spółki, które najbardziej urosły przez ostatnie `lookback` tygodni."
PARAMS = {"lookback": 13}


def scores(market, p, progress=None):
    return {"main": market["close_w"].pct_change(p["lookback"]), "variants": {}}
