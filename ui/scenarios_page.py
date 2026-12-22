import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
import streamlit as st

import scenarios
from market import backtest as bt
from market.charts import animated_chart, equity_chart
from ui.common import data_date, market, run_scenario

# spadek -> czerwony, 0 -> szary, wzrost -> niebieski
DIVERGING = LinearSegmentedColormap.from_list("zwrot", ["#ec4647", "#efefef", "#257de0"])
HORIZONS = {"tydzień": 1, "miesiąc (4 tyg.)": 4}
MODULES = scenarios.load_all()


def param_widget(scenario, name, default):
    key = f"{scenario}:{name}"
    if isinstance(default, bool):
        return st.checkbox(name, default, key=key)
    if isinstance(default, int):
        return int(st.number_input(name, value=default, step=1, key=key))
    if isinstance(default, float):
        return st.number_input(name, value=default, key=key, format="%.4f")
    if isinstance(default, list):
        return st.selectbox(name, default, key=key)
    raise TypeError(f"{scenario}: nieobsługiwany typ parametru {name}")


# ================= PANEL BOCZNY =================

with st.sidebar:
    st.header("Ustawienia wspólne")
    last_year = int(data_date()[:4])
    common = {
        "start_year": st.slider("Start symulacji (rok)", 2010, last_year, 2015),
        "h": HORIZONS[st.radio("Trzymanie spółek", list(HORIZONS), horizontal=True)],
        "top_n": int(st.number_input("Ile spółek kupujemy", 1, 50, 5)),
    }
    universe_size = int(st.number_input("Pula: najpłynniejsze spółki", 20, 400, 150, 10))
    min_size_pct = st.slider("Pula: bez najmniejszych (% wg kapitalizacji)", 0, 80, 30, 5) / 100

    st.header("Konto XTB")
    common["capital"] = float(st.number_input("Kapitał startowy zł", 100, 10_000_000, 10_000, 1000,
                                              help="Od niego zależy, czy przekroczysz darmowy limit obrotu."))
    common["spread"] = st.number_input(
        "Spread + poślizg %", 0.0, 2.0, 0.1, 0.05,
        help="Płacisz na każdej transakcji niezależnie od brokera. Duże spółki ~0,05–0,15%, "
             "małe i średnie ~0,3–1%.") / 100
    with st.expander("Prowizja XTB"):
        st.caption("0% do limitu obrotu w miesiącu kalendarzowym, powyżej prowizja z minimum za zlecenie. "
                   "Sprawdź aktualną tabelę opłat XTB.")
        common["free_limit"] = float(st.number_input("Darmowy obrót zł / miesiąc", 0, 100_000_000, 430_000,
                                                     10_000, help="100 000 EUR × ~4,3"))
        common["commission"] = st.number_input("Prowizja powyżej limitu %", 0.0, 1.0, 0.2, 0.05) / 100
        common["min_fee"] = float(st.number_input("Minimalna prowizja zł / zlecenie", 0, 100, 43, 1,
                                                  help="10 EUR × ~4,3; starsze źródła podają 5 zł"))

    st.header("Scenariusze")
    chosen = st.multiselect("Porównaj", list(MODULES), default=["Momentum"])
    params = {}
    for name in chosen:
        with st.expander(name):
            st.caption(MODULES[name].DESCRIPTION)
            params[name] = {k: param_widget(name, k, v) for k, v in MODULES[name].PARAMS.items()}
    go = st.button("▶ Uruchom", type="primary", width="stretch")

st.title("Scenariusze")

if go:
    results = {}
    for name in chosen:
        bar = st.progress(0.0, text=f"{name}...")
        p = tuple(sorted({**common, **params[name]}.items()))
        results[name] = run_scenario(name, p, universe_size, min_size_pct, data_date(),
                                     _progress=lambda f, t, n=name, b=bar: b.progress(f, text=f"{n}: {t}"))
        bar.empty()
    start = f"{common['start_year']}-01-01"
    st.session_state.run = {"results": results, "common": common,
                            "bench": bt.benchmarks(market(universe_size, min_size_pct), start, common["h"])}

if "run" not in st.session_state:
    st.info("Wybierz scenariusze w panelu po lewej i kliknij **Uruchom**.")
    st.stop()

run = st.session_state.run
results, common, bench = run["results"], run["common"], run["bench"]
lines = {name: r["equity"] for name, r in results.items()} | bench
title = (f"Ze 100 zł od {common['start_year']}: top {common['top_n']} spółek, "
         f"trzymanie {common['h']} tyg., spread {common['spread']:.2%}, kapitał {common['capital']:,.0f} zł")

c1, c2 = st.columns(2)
log = c1.toggle("Skala logarytmiczna", True)
show_variants = c2.toggle("Pokaż warianty (szare)", True)
variants = {f"{n}/{k}": s for n, r in results.items() for k, s in r["variants"].items()} if show_variants else {}

tab_chart, tab_step, tab_anim, tab_years = st.tabs(["Wykres", "Krok po kroku", "Animacja", "Rok po roku"])

with tab_chart:
    st.plotly_chart(equity_chart(lines, variants, log, title), width="stretch")
    st.dataframe(pd.DataFrame({n: bt.summary(s) for n, s in lines.items()}).T.round(1),
                 width="stretch")

with tab_step:
    with_picks = [n for n, r in results.items() if r["picks"]]
    if not with_picks:
        st.info("Ten scenariusz nie ma jednej ścieżki transakcji (np. losowe = wiele prób).")
    else:
        name = st.selectbox("Scenariusz", with_picks)
        periods = results[name]["picks"]
        key = f"step:{name}"
        st.session_state.setdefault(key, 0)
        b1, b2, b3, b4 = st.columns([1, 1, 1, 5])
        if b1.button("⏮ start"):
            st.session_state[key] = 0
        if b2.button("◀ wstecz"):
            st.session_state[key] = max(0, st.session_state[key] - 1)
        if b3.button("dalej ▶"):
            st.session_state[key] = min(len(periods) - 1, st.session_state[key] + 1)
        i = b4.slider("Okres", 0, len(periods) - 1, key=key, label_visibility="collapsed")
        period = periods[i]
        st.plotly_chart(equity_chart(lines, None, log, title, until=period["sprzedaz"]),
                        width="stretch")
        eq = results[name]["equity"]
        st.markdown(f"**Okres {i + 1}/{len(periods)}**: kupno czw. po {period['kupno'].date()}, "
                    f"sprzedaż śr. {period['sprzedaz'].date()} · konto: "
                    f"**{eq.loc[period['sprzedaz']]:.1f} zł**")
        st.dataframe(period["spolki"].mul(100).round(2).rename("zwrot %").to_frame(),
                     width="content")

with tab_anim:
    st.caption("Kliknij ▶ start na wykresie. Suwak pod wykresem przewija w czasie.")
    st.plotly_chart(animated_chart(lines, log, title), width="stretch")

with tab_years:
    st.dataframe(pd.DataFrame({n: bt.yearly(s) for n, s in lines.items()}).round(1)
                 .style.background_gradient(cmap=DIVERGING, vmin=-40, vmax=40), width="stretch")
