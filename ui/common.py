"""Cache wspólny dla stron: dane wczytujemy raz, wyniki scenariuszy pamiętamy także na dysku."""
import streamlit as st

import scenarios
from market.data import last_date, load_market


@st.cache_resource(show_spinner="Wczytywanie danych...")
def market(universe_size, min_size_pct):
    return load_market(universe_size, min_size_pct)


@st.cache_data(persist="disk", show_spinner=False)
def run_scenario(name, params, universe_size, min_size_pct, data_date, _progress=None):
    """data_date jest w kluczu, żeby po aktualizacji danych liczyć od nowa."""
    module = scenarios.load_all()[name]
    return scenarios.run(module, market(universe_size, min_size_pct), dict(params), _progress)


def clear_all():
    st.cache_data.clear()
    st.cache_resource.clear()


def data_date():
    return str(last_date().date())
