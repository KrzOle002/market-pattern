"""Model ML: tabela długa (tydzień, spółka) -> cechy, nauka i przewidywania."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

PRICE_FEATURES = ["ret_1", "ret_4", "ret_13", "ret_26", "vol_13", "dist_high_52", "turnover"]
NEW_FEATURES = PRICE_FEATURES + ["max_21", "ep", "bp", "roe", "size"]
FEATURE_SETS = {"nowe_cechy": NEW_FEATURES, "stare_cechy": PRICE_FEATURES}


def to_long(features, target, universe):
    """Cechy jako percentyle w puli, cel = zwrot ponad średnią puli."""
    cols = {n: t.where(universe).rank(axis=1, pct=True).stack() for n, t in features.items()}
    long = pd.DataFrame(cols)
    tgt = target.where(universe)
    long["target"] = tgt.sub(tgt.mean(axis=1), axis=0).stack()
    long.index.names = ["date", "ticker"]
    return long.dropna(subset=PRICE_FEATURES, how="all")


def make_model(seed):
    return HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=300, random_state=seed,
    )


def _known_before(long, until, h):
    """Tygodnie, których cel (h tygodni do przodu) był znany przed datą `until`."""
    all_dates = long.index.get_level_values("date").unique().sort_values()
    return all_dates[all_dates < pd.Timestamp(until)][:-h]


def train_ensemble(long, feature_names, h, until, seeds):
    """Uczy len(seeds) modeli na tygodniach znanych przed `until`."""
    known = _known_before(long, until, h)
    train = long[long.index.get_level_values("date").isin(known) & long["target"].notna()]
    models = [make_model(s).fit(train[feature_names], train["target"]) for s in seeds]
    return models, known[-1]


def predict_ensemble(models, X):
    return sum(m.predict(X) for m in models) / len(models)


def yearly_walk_forward(long, feature_names, h, years, seeds, progress=None):
    """
    Na początku każdego roku modele uczą się od nowa na tym, co było znane.
    Zwraca {seed: przewidywania (tydzień x spółka)}.
    """
    dates = long.index.get_level_values("date")
    all_dates = dates.unique().sort_values()
    preds = {s: {} for s in seeds}
    for i, year in enumerate(years):
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        known = _known_before(long, start, h)
        train = long[dates.isin(known) & long["target"].notna()]
        test_dates = all_dates[(all_dates >= start) & (all_dates < end)]
        X_test = {d: long.xs(d, level="date")[feature_names] for d in test_dates}
        for seed in seeds:
            model = make_model(seed).fit(train[feature_names], train["target"])
            for d, X in X_test.items():
                preds[seed][d] = pd.Series(model.predict(X), index=X.index)
        if progress:
            progress((i + 1) / len(years), f"rok {year}")
    return {s: pd.DataFrame(p).T.sort_index() for s, p in preds.items()}
