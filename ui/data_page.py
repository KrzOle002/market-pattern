import zipfile

import streamlit as st

from market.update import DEFAULT_ZIP, import_zip, update_online
from ui.common import clear_all, data_date

st.title("Dane")
st.metric("Ostatni dzień notowań w danych", data_date())

st.subheader("Szybko: dopisz brakujące sesje")
st.markdown("""
Spółki z **Yahoo Finance**, WIG20 z **archiwum GPW**. C/Z, C/WK i kapitalizacja są
przeliczone według ceny, bo zysk i kapitał zmieniają się tylko w raportach.
Dzisiejsza sesja jest dostępna po jej zamknięciu (ok. 17:05). Pobieranie trwa około minuty.
""")
if st.button("⬇ Pobierz najnowsze", type="primary"):
    bar = st.progress(0.0)
    try:
        n, warnings, before, after = update_online(lambda f, t: bar.progress(f, t))
        clear_all()
        st.success(f"Dopisano sesje dla {n} spółek. Ostatni dzień: {before.date()} → {after.date()}")
        for w in warnings:
            st.warning(w)
    except OSError as e:
        st.error(f"Błąd połączenia: {e}")

st.subheader("Dokładnie: paczka stooq")
st.markdown("""
Pełna historia od stooq, poprawiona o splity i dywidendy. Nadpisuje też to, co dopisało pobieranie powyżej.
1. Wejdź na [stooq.pl/db/h](https://stooq.pl/db/h/) → Polska, **dzienne**, ASCII → `d_pl_txt.zip`
   (stooq blokuje pobieranie skryptem, więc paczkę ściągasz w przeglądarce).
2. Podaj ścieżkę do pliku i kliknij **Importuj**. Do `data/pl` trafią tylko potrzebne pliki.
""")
path = st.text_input("Ścieżka do d_pl_txt.zip", str(DEFAULT_ZIP))
if st.button("Importuj"):
    try:
        with st.spinner("Rozpakowywanie..."):
            n, before, after = import_zip(path)
        clear_all()
        st.success(f"Zaktualizowano {n} plików. Ostatni dzień: {before.date()} → {after.date()}")
    except (FileNotFoundError, ValueError, OSError, zipfile.BadZipFile) as e:
        st.error(str(e))
