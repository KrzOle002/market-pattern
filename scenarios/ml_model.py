from market.backtest import holding_returns
from market.model import FEATURE_SETS, to_long, yearly_walk_forward

NAME = "Model ML"
DESCRIPTION = ("Gradient boosting przewiduje zwrot ponad średnią puli. Walk-forward: na początku "
               "każdego roku modele uczą się od nowa tylko na tym, co było wtedy znane. "
               "Główna linia = średnia przewidywań wszystkich wariantów (ziaren), szare = pojedyncze.")
PARAMS = {"cechy": list(FEATURE_SETS), "warianty": 10}


def scores(market, p, progress=None):
    R = holding_returns(market["close_w"], market["open_first"], p["h"])
    long = to_long(market["features"], R, market["universe"])
    years = range(p["start_year"], market["close_w"].index[-1].year + 1)
    seeds = list(range(p["warianty"]))
    preds = yearly_walk_forward(long, FEATURE_SETS[p["cechy"]], p["h"], years, seeds, progress)
    return {"main": sum(preds.values()) / len(preds),
            "variants": {f"ziarno {s}": preds[s] for s in seeds}}
