Etap 1 na dziś
Ze stooq.pl ściągnij dane dzienne (CSV) dla 5–6 dużych spółek z WIG20, np. PKO, PKN (Orlen), PZU, KGHM, CDR (CD Projekt), LPP. Wrzuć je do folderu data obok wig20_d.csv.
W nowym pliku, np. etap1.py (stary zostaw jako ściągawkę), napisz pętlę, która wczyta każdy plik i weźmie z niego kolumnę Zamkniecie. Wyniki zbierz w słowniku: klucz to nazwa spółki, wartość to seria cen (ze zrobionym indeksem z dat, jak w lekcji 1).
Połącz słownik w jedną tabelę, gdzie każda spółka to osobna kolumna: pd.concat(slownik, axis=1).
Przytnij od 2015 roku i znormalizuj do 100: każdą kolumnę podziel przez jej pierwszą wartość i pomnóż przez 100. Dzięki temu spółka po 20 zł i spółka po 400 zł startują z tego samego miejsca.
Dodaj WIG20 jako jeszcze jedną kolumnę i narysuj wszystko jednym poleceniem: tabela.plot(), potem plt.show().
