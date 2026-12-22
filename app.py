"""
Menu główne. Uruchom:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Market pattern", layout="wide")
st.navigation([
    st.Page("ui/scenarios_page.py", title="Scenariusze", icon="📈", default=True),
    st.Page("ui/game_page.py", title="Gra (konto demo)", icon="🎲"),
    st.Page("ui/data_page.py", title="Dane", icon="💾"),
]).run()
