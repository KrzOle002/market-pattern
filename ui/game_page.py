import pandas as pd
import streamlit as st

from market import game as g
from market.charts import equity_chart
from ui.common import data_date

MODE_LABELS = {"tydzien": "tydzień", "miesiac": "miesiąc (4 tyg.)"}


@st.cache_resource(show_spinner="Nauka 10 modeli na danych do końca 2024 (raz na sesję)...")
def game_data(h, data_date):
    return g.prepare(h)


with st.sidebar:
    mode = st.radio("Tryb gry", list(g.MODES), format_func=MODE_LABELS.get)
    st.caption("Postęp każdego trybu zapisuje się osobno w folderze saves/.")
    if st.checkbox("Chcę zacząć od nowa"):
        if st.button("Wyzeruj grę", type="secondary"):
            g.reset(mode)
            st.rerun()

st.title(f"Gra: konto demo od 2025 ({MODE_LABELS[mode]})")
st.caption("Decyzja w środę po zamknięciu, kupno w czwartek po otwarciu, sprzedaż w środę po zamknięciu. "
           "Model nie widział danych od 2025 roku.")

game = game_data(g.MODES[mode], data_date())
state = g.load_state(mode)
g.settle(mode, state, game)
d = game["rounds"][state["round"]]

# ================= WYNIKI =================

hist = pd.DataFrame(state["history"]).set_index("data")
hist.index = pd.to_datetime(hist.index)
now = hist.iloc[-1]
cols = st.columns(3)
for col, who in zip(cols, ["Ty", "Model", "WIG20"]):
    col.metric(who, f"{now[who]:.2f} zł", f"{now[who] / g.START_CASH - 1:+.1%}")
if len(hist) > 1:
    st.plotly_chart(equity_chart({c: hist[c] for c in hist.columns}, log=False,
                                 title="Wartość konta po każdej rundzie", y_title="zł"), width="stretch")

log = g.read_log(mode)
last = log[log["sprzedaz"] == str(d.date())] if not log.empty else log
if not last.empty:
    st.subheader(f"Sprzedaż w środę {d.date()}")
    st.dataframe(last[["kto", "spolka", "wlozone", "cena_kupna", "cena_sprzedazy", "wynik_zl", "wynik_proc"]],
                 hide_index=True, width="stretch")

# ================= RUNDA =================

if g.is_over(state, game):
    st.success("Koniec danych, koniec gry! Zaktualizuj dane na stronie **Dane**, żeby grać dalej.")
    st.stop()

pred = game["predictions"][d]
proposal = g.proposal(state, game)
sell_day = game["rounds"][state["round"] + 1]
st.subheader(f"Środa {d.date()}: propozycja modelu")
st.caption(f"Kupno w czwartek rano, sprzedaż w środę {sell_day.date()}.")
st.dataframe(pd.DataFrame({
    "przewidywana przewaga %": (pred[proposal] * 100).round(2),
    "zamknięcie w środę": game["close_w"].loc[d, proposal].round(2),
}), width="content")

extra = st.multiselect("Dodaj inne spółki z puli", [t for t in pred.index if t not in proposal])
st.markdown(f"Masz **{state['cash']:.2f} zł**. Wpisz kwoty:")
amounts = st.data_editor(pd.DataFrame({"kwota zł": 0.0}, index=pd.Index(proposal + extra, name="spółka")),
                         width="content", key=f"alloc:{mode}:{state['round']}")

b1, b2, b3 = st.columns(3)
choice = None
if b1.button("💰 Kupuj", type="primary", width="stretch"):
    choice = amounts["kwota zł"].fillna(0).to_dict()
if b2.button(f"Auto: po równo w top {g.TOP_N}", width="stretch"):
    choice = {t: state["cash"] / g.TOP_N for t in proposal}
if b3.button("Nic nie kupuję", width="stretch"):
    choice = {}
if choice is not None:
    try:
        g.place(mode, state, game, choice)
        st.rerun()
    except ValueError as e:
        st.error(str(e))

with st.expander("Wszystkie transakcje"):
    st.dataframe(log, hide_index=True, width="stretch")
