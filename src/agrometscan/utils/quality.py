"""Analisi dei buchi nei dati orari: da richiamare quando si ha un dubbio sulla qualita'."""
import numpy as np
import pandas as pd

from ..catalog import leggi_specifica
from .aggregation import copertura_giornaliera, giorno_valido


def analisi_buchi(cubo, variabile, stazioni=None, per="anno", stampa=True):
    """Quanti dati mancano e come sono distribuiti i buchi.

    per="anno"     : una riga per anno (tutte le stazioni insieme);
    per="stazione" : una riga per stazione (tutti gli anni insieme).
    Si contano solo le stazioni con almeno un dato in quell'anno.

    Colonne:
      %mancante          : % di ore senza dato (include i periodi prima dell'installazione)
      %buchi_*           : come si dividono le ore mancanti per lunghezza del buco consecutivo
                           (1-2h, 3-5h, 6-23h, 24h o piu'; sommano 100)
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
    for a in anni:
        mt, mg = anno_t == a, anno_g == a
        for j, c in enumerate(cubo.cod_stazione[cols]):
            ok = np.isfinite(x[mt, j])
            if not ok.any():
                continue
            d = np.diff(np.r_[0, (~ok).astype(int), 0])
            lung = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)    # lunghezza di ogni buco
            n = n_ore[mg, j]
            righe.append(dict(
                anno=a, stazione=int(c), ore=len(ok), mancanti=(~ok).sum(),
                b1_2=lung[lung <= 2].sum(), b3_5=lung[(lung >= 3) & (lung <= 5)].sum(),
                b6_23=lung[(lung >= 6) & (lung <= 23)].sum(), b24=lung[lung >= 24].sum(),
                giorni_pieni=(n == 24).sum(), giorni_parziali=((n > 0) & (n < 24)).sum(),
                giorni_vuoti=(n == 0).sum(), giorni_scartati=((n > 0) & ~giorno_ok[mg, j]).sum()))
    df = pd.DataFrame(righe)
    altro = "stazione" if per == "anno" else "anno"
    s = df.groupby(per).sum(numeric_only=True)
    out = pd.DataFrame({("stazioni" if per == "anno" else "anni"): df.groupby(per).size()})
    out["%mancante"] = 100 * s.mancanti / s.ore
    for k, nome in [("b1_2", "%buchi_1-2h"), ("b3_5", "%buchi_3-5h"),
                    ("b6_23", "%buchi_6-23h"), ("b24", "%buchi_24h+")]:
        out[nome] = 100 * s[k] / s.mancanti.replace(0, np.nan)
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

# cubo = ars.carica_cubo()
# variabile = cubo.variabili[11]
# stazioni = cubo.cod_stazione[0]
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
# buchi, ore = elenco_buchi(cubo,variabile,stazioni)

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


def _ha_dati(cubo, variabile, stazioni):
    """True se la variabile ha almeno un dato per le stazioni scelte."""
    x = cubo.dati[:, cubo.indice_variabile(variabile), :][:, cubo.indice_stazione(stazioni)]
    return bool(np.isfinite(x).any())


def elevazione_sole(t_utc, lat, lon):
    t = pd.DatetimeIndex(t_utc)
    ore = t.hour.values + 0.5                     # centro dell'ora, se il timestamp è l'inizio
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + t.dayofyear.values) / 365)
    h = np.deg2rad(15 * (ore + lon / 15 - 12))    # senza equazione del tempo: errore < 20 min
    la = np.deg2rad(lat)
    return np.rad2deg(np.arcsin(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(h)))

def frazione_notte(buchi, coord, offset_utc=0):
    """coord: {stazione: (lat, lon)}; offset_utc: ore da sottrarre a cubo.tempi per avere UTC."""
    out = np.empty(len(buchi))
    for i, r in enumerate(buchi.itertuples()):
        t = pd.date_range(r.inizio - pd.Timedelta(hours=offset_utc), periods=r.lunghezza, freq="h")
        out[i] = (elevazione_sole(t, *coord[r.stazione]) < 0).mean()
    return out

# buchi["notte"] = frazione_notte(buchi, coord)
# pd.crosstab(buchi.classe, buchi.notte.round(1))   # radiazione: massa su 1.0?