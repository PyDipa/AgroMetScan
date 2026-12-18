# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Analisi dei buchi nei dati orari: da richiamare quando si ha un dubbio sulla qualita'."""
import numpy as np
import pandas as pd

from ..catalog import leggi_specifica
from .hourly_index import elevazione_sole
from .aggregation import copertura_giornaliera, giorno_valido

# Quanti dati mancano e come sono distribuiti i buchi per anno o per stazione.
def analisi_buchi(cubo, variabile, stazioni=None, per="anno", stampa=True):
    """Quanti dati mancano e come sono distribuiti i buchi.

    per="anno"     : una riga per anno (tutte le stazioni insieme);
    per="stazione" : una riga per stazione (tutti gli anni insieme).
    Si contano solo le stazioni con almeno un dato in quell'anno.

    Colonne:
      %mancante          : % di ore senza dato (include i periodi prima/dopo la vita della stazione)
      %bordi             : quota (%) delle ore mancanti che sta ai bordi (prima del primo dato o dopo
                           l'ultimo, cioe' stazione non installata o dismessa)
      %buchi_*           : come si dividono le ore dei buchi INTERNI (bordi esclusi, come in elenco_buchi)
                           per lunghezza del buco intero (1-2h, 3-5h, 6-23h, 24h o piu'; sommano 100).
                           Un buco a cavallo di due anni non e' spezzato nella classe, ma le sue ore
                           sono assegnate all'anno in cui cadono
      giorni_pieni       : 24 ore su 24
      giorni_parziali    : con qualche dato ma non tutto
      giorni_vuoti       : nessun dato
      giorni_scartati    : parziali scartati dalla regola di copertura di aggrega()
                           (medie/max/min: una fascia da 6 ore senza dati; cumulati: meno di 20 ore)
    """
    spec = leggi_specifica(variabile)
    cols = cubo.indice_stazione(stazioni)
    x = cubo.dati[:, cubo.indice_variabile(variabile), :][:, cols]
    giorni, n_ore, fasce_ok = copertura_giornaliera(x, cubo.tempi)
    giorno_ok = giorno_valido(n_ore, fasce_ok, spec.aggregazione)
    anno_t = cubo.tempi.astype("datetime64[Y]").astype(int) + 1970
    anno_g = giorni.astype("datetime64[Y]").astype(int) + 1970
    anni = cubo.attributi.get("anni", np.unique(anno_t))

    righe = []
    for j, c in enumerate(cubo.cod_stazione[cols]):
        ok = np.isfinite(x[:, j])
        if not ok.any():
            continue
        # ore dei buchi INTERNI (tra primo e ultimo dato), divise per lunghezza del buco INTERO
        # (non spezzato a fine anno); ogni ora e' assegnata all'anno in cui cade
        primo, ultimo = ok.argmax(), len(ok) - ok[::-1].argmax()
        o = ok[primo:ultimo]
        inizio_buco = ~o & np.r_[True, o[:-1]]
        id_buco = np.cumsum(inizio_buco) - 1                       # numero del buco a cui appartiene ogni ora
        lung_ora = np.bincount(id_buco[~o])[id_buco[~o]]           # lunghezza del buco di ogni ora mancante
        classe = np.digitize(lung_ora, [3, 6, 24])                 # 0: 1-2h, 1: 3-5h, 2: 6-23h, 3: 24h+
        anno_ora = anno_t[primo:ultimo][~o]
        for a in anni:
            mt, mg = anno_t == a, anno_g == a
            ok_a = ok[mt]
            if not ok_a.any():
                continue
            b = np.bincount(classe[anno_ora == a], minlength=4)
            n = n_ore[mg, j]
            righe.append(dict(
                anno=a, stazione=int(cubo.cod_stazione[cols][j]), ore=len(ok_a), mancanti=(~ok_a).sum(),
                b1_2=b[0], b3_5=b[1], b6_23=b[2], b24=b[3],
                giorni_pieni=(n == 24).sum(), giorni_parziali=((n > 0) & (n < 24)).sum(),
                giorni_vuoti=(n == 0).sum(), giorni_scartati=((n > 0) & ~giorno_ok[mg, j]).sum()))
    df = pd.DataFrame(righe)
    s = df.groupby(per).sum(numeric_only=True)
    out = pd.DataFrame({("stazioni" if per == "anno" else "anni"): df.groupby(per).size()})
    interne = s.b1_2 + s.b3_5 + s.b6_23 + s.b24                  # ore mancanti dei soli buchi interni
    out["%mancante"] = 100 * s.mancanti / s.ore
    out["%bordi"] = 100 * (s.mancanti - interne) / s.mancanti.replace(0, np.nan)
    for k, nome in [("b1_2", "%buchi_1-2h"), ("b3_5", "%buchi_3-5h"),
                    ("b6_23", "%buchi_6-23h"), ("b24", "%buchi_24h+")]:
        out[nome] = 100 * s[k] / interne.replace(0, np.nan)
    for k in ["giorni_pieni", "giorni_parziali", "giorni_vuoti", "giorni_scartati"]:
        out[k] = s[k]
    out = out.round(1)
    if stampa:
        print(f"Buchi di '{variabile}' (regola: {spec.aggregazione})")
        with pd.option_context("display.width", 220, "display.max_columns", None):
            print(out)
    return out


# ====================================================================================
# BUCHI STRATIFICATI: lunghezza x ora del giorno x stagione
# (base per creare in futuro buchi sintetici realistici sulle serie complete)
# ====================================================================================
BIN_LUNGHEZZA = [1, 2, 3, 6, 12, 24, 72, np.inf]
ETICHETTE_LUNGHEZZA = ["1h", "2h", "3-5h", "6-11h", "12-23h", "24-71h", "72h+"]
STAGIONE = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}

# helper per analii stratificata: trova i buchi, loro lunghezza etc per sigola varibile, tutte le stazioni
def elenco_buchi(cubo, variabile, stazioni=None):
    """Un buco = serie di ore consecutive senza dato di una stazione.
    Ritorna (buchi, ore_osservate):
      - buchi        : DataFrame, una riga per buco, con
      [stazione, inizio, lunghezza (ore), ora (0-23 di inizio), stagione, fascia (6 ore) e classe di lunghezza];

      - ore_osservate: ore totali delle stazioni tra il primo e l'ultimo dato (serve per le frequenze).
    I buchi ai bordi (prima del primo dato o dopo l'ultimo) sono esclusi: non si sa quanto durano
    (stazione non ancora installata o dismessa)."""
    cols = cubo.indice_stazione(stazioni)
    x = cubo.dati[:, cubo.indice_variabile(variabile), :][:, cols]
    pezzi, ore_osservate = [], 0
    for j, c in enumerate(cubo.cod_stazione[cols]):
        ok = np.isfinite(x[:, j])
        if not ok.any():
            continue                                    # variabile mai misurata da questa stazione
        primo, ultimo = ok.argmax(), len(ok) - ok[::-1].argmax()
        ore_osservate += ultimo - primo
        ok = ok[primo:ultimo]                           # tolgo i bordi: restano solo buchi interni
        d = np.diff(np.r_[1, ok.astype(int), 1])        # -1 = inizio buco, +1 = fine buco
        inizi, fini = np.flatnonzero(d == -1), np.flatnonzero(d == 1)
        pezzi.append(pd.DataFrame({"stazione": int(c), "lunghezza": fini - inizi,
                                   "inizio": cubo.tempi[primo + inizi]}))
    if not pezzi:
        return pd.DataFrame(), 0                        # nessuna stazione ha dati di questa variabile
    buchi = pd.concat(pezzi, ignore_index=True)
    buchi["ora"] = buchi.inizio.dt.hour
    buchi["stagione"] = buchi.inizio.dt.month.map(STAGIONE)
    buchi["fascia"] = pd.cut(buchi.ora, [0, 6, 12, 18, 24], right=False,
                             labels=["00-05", "06-11", "12-17", "18-23"])
    buchi["classe"] = pd.cut(buchi.lunghezza, BIN_LUNGHEZZA, right=False, labels=ETICHETTE_LUNGHEZZA)
    return buchi, ore_osservate
# ESEMPIO:
# cubo = ams.carica_cubo()
# variabile = cubo.variabili[11]
# stazioni = cubo.cod_stazione[0]
# buchi, ore = elenco_buchi(cubo,variabile,stazioni)


# Per ogni variabile (default: tutte) conta i buchi per lunghezza, stagione e ora del giorno
# usa la funzione elenco_buchi quando si cala dentro la singola variabile
def analisi_buchi_stratificata(cubo, variabili=None, stazioni=None, stampa=True):
    """Per ogni variabile (default: tutte) conta i buchi per lunghezza, stagione e ora del giorno.
    L'ora e la stagione sono quelle di INIZIO del buco.
    Ogni ora del giorno e ogni stagione hanno la stessa esposizione,
    quindi i conteggi sono confrontabili fra loro.
    Ritorna un dict {variabile: DataFrame dei buchi} (vedi elenco_buchi)."""
    risultati = {}
    for v in (variabili or cubo.variabili):
        buchi, ore = elenco_buchi(cubo, v, stazioni) if _ha_dati(cubo, v, stazioni) else (None, 0)
        if buchi is None or buchi.empty:
            if stampa:
                print(f"\n=== {v}: nessun buco interno (o variabile mai misurata)")
            continue
        risultati[v] = buchi
        if stampa:
            print(f"\n=== {v}: {len(buchi)} buchi, {buchi.lunghezza.sum()} ore perse su {ore} osservate "
                  f"({1000 * len(buchi) / ore:.2f} buchi ogni 1000 ore)")
            print(pd.crosstab(buchi.classe, buchi.stagione, margins=True).iloc[:, :],
                  pd.crosstab(buchi.classe, buchi.fascia, margins=True), sep="\n\n")
    return risultati


# HEPER MINORI
def _ha_dati(cubo, variabile, stazioni):
    """True se la variabile ha almeno un dato per le stazioni scelte."""
    x = cubo.dati[:, cubo.indice_variabile(variabile), :][:, cubo.indice_stazione(stazioni)]
    return bool(np.isfinite(x).any())


def frazione_notte(buchi, coord, offset_utc=0):
    """coord: {stazione: (lat, lon)}; offset_utc: ore da sottrarre a cubo.tempi per avere UTC."""
    out = np.empty(len(buchi))
    for i, r in enumerate(buchi.itertuples()):
        t = pd.date_range(r.inizio - pd.Timedelta(hours=offset_utc), periods=r.lunghezza, freq="h")
        out[i] = (elevazione_sole(t, *coord[r.stazione]) < 0).mean()
    return out

# buchi["notte"] = frazione_notte(buchi, coord)
# pd.crosstab(buchi.classe, buchi.notte.round(1))   # radiazione: massa su 1.0?

# ====================================================================================
# VERIFICHE: buchi e posizione del sole, concentrazione, gruppi di sensori
# ====================================================================================
def nan_per_elevazione(cubo, variabile="Radiazione totale oraria", offset_utc=0, ok_min=0.5):
    """% di ore senza dato (e % di zeri) per elevazione del sole, tutte le stazioni insieme.
    Serve a capire se la mancanza e' legata alla luce (notte, alba, tramonto): per la radiazione
    un valore nullo notturno registrato come NaN farebbe salire %nan nelle classi di elevazione < 0.
    Si usano solo le ore tra il primo e l'ultimo dato di ogni stazione, e si saltano le stazioni
    con meno di ok_min di dati validi in quell'intervallo (sensore praticamente assente).
    offset_utc: ore da sottrarre a cubo.tempi per avere UTC."""
    x = cubo.dati[:, cubo.indice_variabile(variabile), :]
    t = pd.DatetimeIndex(cubo.tempi) - pd.Timedelta(hours=offset_utc)
    bordi = [-90, -12, -6, 0, 6, 12, 30, 90]
    tot = 0
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if not ok.any():
            continue
        primo, ultimo = ok.argmax(), len(ok) - ok[::-1].argmax()
        if ok[primo:ultimo].mean() < ok_min:
            continue
        el = elevazione_sole(t[primo:ultimo], cubo.meta["lat"][j], cubo.meta["lon"][j])
        df = pd.DataFrame({"elevazione": pd.cut(el, bordi), "nan": ~ok[primo:ultimo],
                           "zero": x[primo:ultimo, j] == 0})
        tot = tot + df.groupby("elevazione", observed=False).agg(ore=("nan", "size"), nan=("nan", "sum"),
                                                                 zero=("zero", "sum"))
    tot["%nan"] = 100 * tot.nan / tot.ore
    tot["%zero"] = 100 * tot.zero / tot.ore
    return tot[["ore", "%nan", "%zero"]].round(1)

# alimenato da output della funzione elenco_buchi
def concentrazione_buchi(buchi, n=10):
    """
    Dopo aver profilato la tiplogia dei buchi con elenco_buchi, questa funzione deduce
    quanto pesano poche stazioni/anni sulle ore perse (buchi = DataFrame di elenco_buchi).
    Stampa e ritorna le ore perse per (stazione, anno), in ordine decrescente.
    buchi = DataFrame in output >> buchi, ore_osservate = ams.elenco_buchi(cubo, VAR)
    """
    sa = buchi.groupby(["stazione", buchi.inizio.dt.year]).lunghezza.sum().sort_values(ascending=False)
    quota = sa.cumsum() / sa.sum()
    st = buchi.groupby("stazione").lunghezza.sum().sort_values(ascending=False)
    uno = buchi[buchi.lunghezza == 1]
    uno_sa = uno.groupby(["stazione", uno.inizio.dt.year]).size().sort_values(ascending=False)
    print(f"{len(sa)} stazione-anni con buchi; ore perse: i primi {n} stazione-anni fanno il "
          f"{100 * quota.iloc[n - 1]:.0f}%, per arrivare al 50% ne bastano {int((quota < 0.5).sum() + 1)}")
    print(f"prime 5 stazioni: {100 * st.iloc[:5].sum() / st.sum():.0f}% delle ore perse {list(st.index[:5])}")
    print(f"buchi da 1 ora: i primi {n} stazione-anni fanno il {100 * uno_sa.iloc[:n].sum() / uno_sa.sum():.0f}%")
    return sa


def gruppi_sensori(cubo, soglia=0.8, passo=7):
    """Quali variabili hanno buchi negli stessi momenti (stesso sensore o stesso datalogger).
    Per ogni coppia: correlazione (phi) tra le maschere "ora senza dato", sulle ore in cui entrambe
    sono osservate (tra primo e ultimo dato di ogni stazione). Si usa un'ora ogni `passo` per
    alleggerire (7 non e' multiplo di 24: tutte le ore del giorno sono campionate).
    Ritorna (matrice di correlazione, gruppi). Un gruppo = variabili collegate da phi > soglia."""
    maschere = {}
    for i, v in enumerate(cubo.variabili):
        ok = np.isfinite(cubo.dati[::passo, i, :])
        ha = ok.any(axis=0)
        primo = np.where(ha, ok.argmax(axis=0), 0)
        ultimo = np.where(ha, len(ok) - ok[::-1].argmax(axis=0), 0)
        ora = np.arange(len(ok))[:, None]
        dentro = (ora >= primo) & (ora < ultimo)                 # tra primo e ultimo dato
        maschere[v] = np.where(dentro, (~ok).astype(np.float32), np.nan).ravel()
    corr = pd.DataFrame(maschere).corr(min_periods=20000)
    gruppi, da_fare = [], list(corr.columns)
    while da_fare:
        g = [da_fare.pop(0)]
        for v in g:                                              # aggiungo i collegati, anche a catena
            vicini = [w for w in da_fare if corr.loc[v, w] > soglia]
            g += vicini
            da_fare = [w for w in da_fare if w not in vicini]
        gruppi.append(g)
    return corr, gruppi


def energia_persa_giorni(cubo, variabile="Radiazione totale oraria", ok_min=0.5, stampa=True):
    """Per i giorni parziali (almeno un'ora mancante) quanta energia solare si perde.
    Peso di ogni ora = max(sin(elevazione), 0): approssima la radiazione di cielo sereno.
    energia_persa (%) = peso delle ore mancanti / peso di tutte le ore del giorno.
    Si usano solo i giorni di calendario completi, tra primo e ultimo dato di ogni stazione,
    e le stazioni con almeno ok_min di dati validi in quell'intervallo.
    Ritorna un DataFrame con una riga per stazione-giorno; stampa il confronto con la regola
    "giorno tenuto se almeno 20 ore valide" (quella dei cumulati in aggrega)."""
    x = cubo.dati[:, cubo.indice_variabile(variabile), :]
    t = pd.DatetimeIndex(cubo.tempi)
    giorno = t.floor("D")
    pezzi = []
    for j, cod in enumerate(cubo.cod_stazione):
        ok = np.isfinite(x[:, j])
        if not ok.any():
            continue
        primo, ultimo = ok.argmax(), len(ok) - ok[::-1].argmax()
        if ok[primo:ultimo].mean() < ok_min:
            continue
        el = elevazione_sole(t[primo:ultimo], cubo.meta["lat"][j], cubo.meta["lon"][j])
        peso = np.clip(np.sin(np.deg2rad(el)), 0, None)
        mancante = ~ok[primo:ultimo]
        df = pd.DataFrame({"giorno": giorno[primo:ultimo], "peso": peso, "peso_mancante": peso * mancante,
                           "mancante": mancante})
        d = df.groupby("giorno").agg(ore=("mancante", "size"), ore_mancanti=("mancante", "sum"),
                                     peso=("peso", "sum"), peso_mancante=("peso_mancante", "sum"))
        d = d[(d.ore == 24) & (d.ore_mancanti > 0) & (d.peso > 0)]
        pezzi.append(pd.DataFrame({"stazione": int(cod), "ore_mancanti": d.ore_mancanti,
                                   "energia_persa": 100 * d.peso_mancante / d.peso}))
    out = pd.concat(pezzi).reset_index()
    if stampa:
        regola = np.where(24 - out.ore_mancanti >= 20, "tenuto", "scartato")
        classe = pd.cut(out.energia_persa, [-1, 5, 10, 25, 50, 101], labels=["<5%", "5-10%", "10-25%", "25-50%", ">50%"])
        print(f"{variabile}: {len(out)} giorni-stazione parziali; energia solare persa per esito della regola delle 20 ore")
        print(pd.crosstab(classe.rename("energia_persa"), pd.Series(regola, name="regola_20h"), margins=True))
    return out


# ====================================================================================
#  STIMA DELL'ERRORE ATTRAVERSO L'IMPLEMETAZIONE Di BUCHI ARTIFICIALI
# ====================================================================================



# ====================================================================================
#  GAP FILLING
# ====================================================================================

def riempi_1h(x, pioggia=False):
    """x: (ore, stazioni). Riempie solo le ore isolate (entrambi i vicini presenti).
    Ritorna (x riempito, maschera dei valori riempiti)."""
    prima, dopo, centro = x[:-2], x[2:], x[1:-1]
    buco = np.isnan(centro) & np.isfinite(prima) & np.isfinite(dopo)
    if pioggia:
        buco &= (prima == 0) & (dopo == 0)
    y = x.copy()
    y[1:-1][buco] = 0.0 if pioggia else 0.5 * (prima[buco] + dopo[buco])
    flag = np.zeros(x.shape, bool)
    flag[1:-1] = buco
    return y, flag

