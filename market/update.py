"""
Aktualizacja danych w data/pl. Dwa sposoby:

1. ONLINE (dopisanie brakujących sesji, np. w środę wieczorem przed decyzją):
     spółki       Yahoo Finance (TICKER.WA), zgodne ze stooq co do grosza: open, close, wolumen
     WIG20        archiwum notowań GPW (gpw.pl/archiwum-notowan)
     C/Z, C/WK, kapitalizacja   przeliczone z ostatniej wartości stooq według zmiany ceny
                  (zysk i kapitał własny zmieniają się tylko w raportach kwartalnych)
   Dopisuje wiersze na końcu plików w tym samym formacie co stooq.
   Dzisiejsza sesja dochodzi dopiero po jej zamknięciu (ok. 17:05).

2. PACZKA stooq d_pl_txt.zip (pełna, poprawiona historia; nadpisuje też to, co dopisało ONLINE).
   Stooq blokuje pobieranie skryptem, więc paczkę ściągasz ręcznie:
   stooq.pl -> Dane historyczne (stooq.pl/db/h) -> Polska, dzienne, ASCII -> d_pl_txt.zip.
   Wyciągamy tylko to, czego używamy:
     wse stocks/*.txt                     ceny spółek
     wse stocks indicators/*_{pe,pb,mv}   C/Z, C/WK, kapitalizacja
     wse indices/wig20.txt                poprzeczka

Z terminala:  python -m market.update                 (online)
              python -m market.update d_pl_txt.zip    (paczka)
"""
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import pandas as pd

from market.data import BASE, IND_DIR, INDEX_DIR, INDICATORS, STOCKS_DIR, clear_cache, last_date, load_prices

DEFAULT_ZIP = Path.home() / "Downloads" / "d_pl_txt.zip"

# ---------------------------------------------------------------- paczka stooq


def _target(member):
    """Ścieżka w data/pl dla potrzebnego pliku z paczki albo None."""
    parts = PurePosixPath(member.replace("\\", "/")).parts
    if "pl" not in parts or not member.endswith(".txt"):
        return None
    rel = parts[parts.index("pl") + 1:]
    if len(rel) != 2:
        return None
    folder, name = rel
    stem = name[:-4]
    wanted = (folder == "wse stocks"
              or (folder == "wse stocks indicators" and stem.rsplit("_", 1)[-1] in INDICATORS)
              or (folder == "wse indices" and stem == "wig20"))
    return BASE / folder / name if wanted else None


def import_zip(path=DEFAULT_ZIP):
    """Nadpisuje potrzebne pliki z paczki. Zwraca (liczba plików, data przed, data po)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Nie ma pliku {path}")
    before = last_date()
    count = 0
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            target = _target(info.filename)
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))
            count += 1
    if count == 0:
        raise ValueError("W paczce nie ma plików z danymi PL (czy to na pewno d_pl_txt.zip?)")
    clear_cache()
    return count, before, last_date()


# ---------------------------------------------------------------- online

# GPW zrywa połączenia bez nagłówków przeglądarki
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
           "Accept": "*/*", "Accept-Language": "pl"}
ACTIVE_DAYS = 14        # spółki bez notowań dłużej niż to (wycofane) pomijamy
SPLIT_TOLERANCE = 0.02  # różnica cen na wspólnej sesji większa niż to = split/scalenie, nie dopisujemy


def _get(url, tries=4):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=20) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            error = e
        except OSError as e:
            error = e
        time.sleep(1 + 2 * attempt)
    raise error


def _yahoo(ticker, since):
    """Sesje od `since` (włącznie) z Yahoo; bez trwającej dziś sesji i dni bez handlu."""
    start = int(pd.Timestamp(since).timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker.upper()}.WA"
           f"?period1={start}&period2={int(time.time()) + 86400}&interval=1d")
    res = json.loads(_get(url))["chart"]["result"][0]
    if "timestamp" not in res:
        return pd.DataFrame()
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(res["timestamp"], unit="s"))
    session = res["meta"].get("currentTradingPeriod", {}).get("regular", {})
    if session and time.time() < session["end"] + 600:        # sesja jeszcze trwa
        df = df[df.index < pd.to_datetime(session["start"], unit="s")]
    df.index = df.index.normalize()
    return df.dropna()[lambda d: d["volume"] > 0].rename(columns={"volume": "vol"})


def _number(text):
    return float(text.replace("\xa0", "").replace(" ", "").replace(",", "."))


def _gpw_wig20(day):
    """(open, high, low, close) WIG20 z archiwum GPW albo None, jeśli tego dnia nie było sesji."""
    html = _get("https://www.gpw.pl/archiwum-notowan?fetch=0&type=1&instrument=WIG20"
                f"&date={day:%d-%m-%Y}").decode("utf-8", "replace")
    for row in re.findall(r"<tr.*?</tr>", html, re.S):
        cells = [re.sub(r"<[^>]+>|&nbsp;", " ", c).strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if cells and cells[0] == "WIG20":
            return tuple(_number(c) for c in cells[3:7])
    return None


def _append(path, name, rows):
    """Dopisuje wiersze (data, o, h, l, c, wol) w formacie stooq."""
    with open(path, "a", newline="") as f:
        for day, o, h, l, c, v in rows:
            f.write(f"{name},D,{day:%Y%m%d},000000,{o:g},{h:g},{l:g},{c:g},{int(v)},0\r\n")


def _last_day(path):
    """Data ostatniego wiersza pliku stooq bez wczytywania całości."""
    with open(path, "rb") as f:
        f.seek(max(0, f.seek(0, 2) - 300))
        line = f.read().splitlines()[-1].decode()
    return pd.Timestamp(line.split(",")[2])


def _update_stock(path):
    """Dopisuje brakujące sesje spółki i jej wskaźników. Zwraca (liczba sesji, ostrzeżenie|None)."""
    ticker = path.stem
    old = load_prices(path)
    last = old.index[-1]
    try:
        new = _yahoo(ticker, last)
    except urllib.error.HTTPError as e:
        return 0, f"{ticker}: brak w Yahoo ({e.code})"
    except (OSError, KeyError, TypeError, ValueError) as e:
        return 0, f"{ticker}: błąd pobierania ({e})"
    if last in new.index:
        diff = abs(new.loc[last, "close"] / old["close"].iloc[-1] - 1)
        if diff > SPLIT_TOLERANCE:
            return 0, f"{ticker}: ceny nie pasują do stooq ({diff:.0%}), pewnie split - weź paczkę stooq"
    new = new[new.index > last].round(4)
    if new.empty:
        return 0, None
    _append(path, ticker.upper(), new[["open", "high", "low", "close", "vol"]].itertuples())

    # wskaźniki: ta sama wartość fundamentalna, nowa cena
    base_close = old["close"].iloc[-1]
    for kind in INDICATORS:
        ind_path = IND_DIR / f"{ticker}_{kind}.txt"
        if not ind_path.exists() or ind_path.stat().st_size == 0:
            continue
        ind = load_prices(ind_path)
        if ind.index[-1] != last:          # wskaźnik nieaktualny - nie zgadujemy
            continue
        k = ind["close"].iloc[-1] / base_close
        _append(ind_path, f"{ticker.upper()}_{kind.upper()}",
                ((d, r.open * k, r.high * k, r.low * k, r.close * k, 0) for d, r in new.iterrows()))
    return len(new), None


def update_online(progress=None):
    """
    Dopisuje sesje od ostatniej w danych do dziś. progress(ułamek, tekst) - opcjonalny pasek.
    Zwraca (zaktualizowane spółki, ostrzeżenia, data przed, data po).
    """
    before = last_date()
    paths = [p for p in STOCKS_DIR.glob("*.txt") if p.stat().st_size > 0]
    active = [p for p in paths if (before - _last_day(p)).days <= ACTIVE_DAYS]

    updated, warnings = 0, []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (n, warn) in enumerate(pool.map(_update_stock, active), 1):
            updated += n > 0
            if warn:
                warnings.append(warn)
            if progress:
                progress(i / (len(active) + 1), f"spółki {i}/{len(active)}")

    wig_path = INDEX_DIR / "wig20.txt"
    rows = []
    for day in pd.bdate_range(before + pd.Timedelta(days=1), pd.Timestamp.today().normalize()):
        try:
            ohlc = _gpw_wig20(day)
        except OSError as e:
            warnings.append(f"WIG20 {day.date()}: GPW nie odpowiada ({e})")
            break                                   # bez dziury w środku: następne dni dociągnie kolejny raz
        if ohlc:
            rows.append((day, *ohlc, 0))
    _append(wig_path, "WIG20", rows)
    if progress:
        progress(1.0, "gotowe")

    clear_cache()
    return updated, warnings, before, last_date()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        n, before, after = import_zip(sys.argv[1])
        print(f"Zaktualizowano {n} plików. Ostatni dzień: {before.date()} -> {after.date()}")
    else:
        n, warnings, before, after = update_online(lambda f, t: print(f"\r{t}   ", end=""))
        print(f"\nDopisano sesje dla {n} spółek. Ostatni dzień (WIG20): {before.date()} -> {after.date()}")
        for w in warnings:
            print("  uwaga:", w)
