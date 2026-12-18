# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Grafica: separata dal calcolo. Le funzioni ricevono il Cubo e restituiscono la Figure."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ..catalog import leggi_specifica
from .aggregation import mensile_per_anno
from .quality import elenco_buchi, ETICHETTE_LUNGHEZZA
from .statistics import statistiche_profilo_mensile

# shapefile del Lazio (EPSG:4326) distribuito con la libreria
SHAPE_LAZIO = Path(__file__).parent.parent / "shapefiles" / "lazio.shp"

MAX_FIGURE      = 5   # figure massime di Cubo.profilo_mensile con unisci_stazioni=False
MAX_EVIDENZIATI = 3   # anni evidenziabili sopra le bande percentili

MESI = ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu", "Lug", "Ago", "Set", "Ott", "Nov", "Dic"]


def plot_mappa_stazioni(cubo, shapefile=None, stazioni=None, ax=None, etichette=True,
                        margine=0.2, dimensione_font=7, punti=True):
    """Mappa della regione con le stazioni (punti rossi) e il loro codice.

    cubo            : Cubo da cui leggere codici e coordinate (cubo.meta['lat'], ['lon'])
    shapefile       : percorso di un .shp in EPSG:4326 (default: lazio.shp della libreria)
    stazioni        : lista dei codici stazione da mappare; None = tutte
    ax              : assi matplotlib su cui disegnare; None = crea una nuova figura
    etichette       : True scrive accanto a ogni punto il codice stazione
    margine         : gradi di spazio attorno al contorno della regione
    dimensione_font : dimensione del testo delle etichette
    punti           : False non disegna i punti rossi (serve a plot_mappa_disponibilita)

    Ritorna la Figure. Le stazioni senza coordinate vengono escluse (con un avviso).
    """
    import geopandas as gpd     # serve solo qui: lo importo dentro la funzione

    shapefile = SHAPE_LAZIO if shapefile is None else shapefile
    if "lat" not in cubo.meta or "lon" not in cubo.meta:
        raise ValueError("Il cubo non ha metadati lat/lon")
    idx = cubo.indice_stazione(stazioni)
    lat, lon, codici = cubo.meta["lat"][idx], cubo.meta["lon"][idx], cubo.cod_stazione[idx]

    # check su possibili assenze di lat/lon
    senza = ~(np.isfinite(lat) & np.isfinite(lon))
    if senza.any():
        print(f"Attenzione: {senza.sum()} stazioni senza coordinate, escluse: {codici[senza].tolist()}")
        lat, lon, codici = lat[~senza], lon[~senza], codici[~senza]

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    else:
        fig = ax.figure

    # contorno della regione
    regione = gpd.read_file(shapefile)
    regione.plot(ax=ax, color="tab:olive", edgecolor="k", linewidth=0.4, alpha=0.3)
    x0, y0, x1, y1 = regione.total_bounds
    ax.set_xlim(x0 - margine, x1 + margine)
    ax.set_ylim(y0 - margine, y1 + margine)
    ax.set_aspect(1 / np.cos(np.deg2rad((y0 + y1) / 2)))   # 1 grado di lon < 1 grado di lat

    # stazioni
    if punti:
        ax.scatter(lon, lat, s=18, c="tab:red", edgecolor="k", linewidth=0.4, zorder=3)
    if etichette:
        for c, la, lo in zip(codici, lat, lon):
            ax.annotate(str(int(c)), (lo, la), xytext=(3, 3), textcoords="offset points",
                        fontsize=dimensione_font, zorder=4)

    ax.grid(linewidth=0.3, color="0.6", linestyle=":")
    ax.set_xlabel("Longitudine [°E]")
    ax.set_ylabel("Latitudine [°N]")
    ax.set_title(f"Stazioni (n={len(codici)})")
    return fig



# ====================================================================================
# MAPPA DELLA DISPONIBILITA': colore = anni di serie, forma = set di variabili
# ====================================================================================
# (ultimo limite in anni, nome, colore): <=5 rosso, 6-10 arancione, 11-15 giallo, 16-20 verde chiaro, >20 verde scuro
CLASSI_ANNI = [(5, "<= 5 anni", "red"), (10, "6-10 anni", "orange"), (15, "11-15 anni", "gold"),
               (20, "16-20 anni", "lightgreen"), (np.inf, "> 20 anni", "darkgreen")]
BASE = ["Temperatura media oraria a 2 m", "Temperatura minima oraria a 2 m",
        "Temperatura massima oraria a 2 m", "Precipitazione oraria", "Umidità relativa aria a 2 m media oraria"]
RADIAZIONE = ["Radiazione totale oraria"]
LUCE = ["Radiazione totale oraria", "Eliofania oraria", "Radiazione fot. att.totale oraria"]   # radiazione, eliofania, PAR
DERIVATE = ["ETo FAO56"]            # calcolata, non misurata: fuori da set e classifica
# set -> (forma, descrizione)
SET_VARIABILI = {1: ("o", "set 1: base (anche incompleta)"), 2: ("s", "set 2: base + radiazione"),
                 3: ("D", "set 3: base + radiazione + eliofania + PAR")}


def plot_mappa_disponibilita(cubo, ultimi_anni=5, etichette=False, ax=None, stampa=True):
    """Mappa delle stazioni: colore = anni di serie storica, forma = set di variabili misurate.

    COLORE. Anni tra il primo e l'ultimo dato di una qualsiasi variabile della stazione
    (<=5 rosso, 6-10 arancione, 11-15 giallo, 16-20 verde chiaro, >20 verde scuro).
    FORMA. Set di variabili con almeno un dato in tutti gli anni presenti nel cubo.
    Base = temperatura media, minima e massima + precipitazione + umidità dell'aria.
      set 1 cerchio  : base (o meno)
      set 2 quadrato : base + radiazione totale
      set 3 diamante : base + radiazione totale + eliofania + PAR
    x SOTTILE sul marker: stazione dismessa, nessun dato di nessuna variabile negli ultimi `ultimi_anni` anni.
    Stampa la classifica delle variabili (ETo esclusa) per numero di stazioni con dati
    negli ultimi `ultimi_anni` anni (solo la classifica usa questo periodo).
    Conta solo se un dato esiste: riempire i buchi interni non cambia ne' mappa ne' classifica.

    Ritorna (Figure, DataFrame per stazione con anni_serie, insieme e dismessa).
    """
    import pandas as pd
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    S, V = len(cubo.cod_stazione), len(cubo.variabili)
    recenti = cubo.tempi >= cubo.tempi[-1] - np.timedelta64(int(ultimi_anni * 365.25 * 24), "h")

    # primo/ultimo dato di ogni stazione (qualsiasi variabile); variabili presenti in tutto il cubo
    # (ha_dato, per i set) e solo negli ultimi anni (ha_recente, per la classifica)
    primo, ultimo = np.full(S, len(cubo.tempi)), np.zeros(S, int)
    ha_dato, ha_recente = np.zeros((V, S), bool), np.zeros((V, S), bool)
    for i in range(V):
        ok = np.isfinite(cubo.dati[:, i, :])
        ha = ok.any(axis=0)
        primo = np.where(ha, np.minimum(primo, ok.argmax(axis=0)), primo)
        ultimo = np.where(ha, np.maximum(ultimo, len(ok) - ok[::-1].argmax(axis=0)), ultimo)
        ha_dato[i] = ha
        ha_recente[i] = ok[recenti].any(axis=0)
    anni_serie = np.where(ultimo > primo, (ultimo - primo) / (365.25 * 24), 0.0)
    classe = np.digitize(anni_serie, [c[0] for c in CLASSI_ANNI[:-1]], right=True)   # 0..4

    # set di variabili
    def presenti(nomi):
        return ha_dato[[cubo.indice_variabile(n) for n in nomi]].all(axis=0)
    base = presenti(BASE)
    insieme = np.select([base & presenti(LUCE), base & presenti(RADIAZIONE)], [3, 2], default=1)

    dismessa = (ultimo > primo) & ~ha_recente.any(axis=0)       # ha avuto dati, ma non negli ultimi anni

    # classifica delle variabili
    if stampa:
        n = ha_recente.sum(axis=1)
        tab = pd.DataFrame({"variabile": cubo.variabili, "stazioni": n, "% stazioni": (100 * n / S).round(1)})
        tab = tab[~tab.variabile.isin(DERIVATE)].sort_values("stazioni", ascending=False, kind="stable")
        print(f"Variabili con dati negli ultimi {ultimi_anni} anni ({S} stazioni nel cubo):")
        print(tab.to_string(index=False))

    # mappa: contorno e coordinate dalla mappa semplice, poi i marker
    if ax is None:
        ax = plt.subplots(figsize=(9, 9))[1]
    fig = plot_mappa_stazioni(cubo, ax=ax, etichette=etichette, punti=False)
    lat, lon = cubo.meta["lat"], cubo.meta["lon"]
    colori = np.array([c[2] for c in CLASSI_ANNI])[classe]
    for k, (forma, _) in SET_VARIABILI.items():
        m = (insieme == k) & np.isfinite(lat) & np.isfinite(lon)
        ax.scatter(lon[m], lat[m], marker=forma, c=colori[m], s=70, linewidth=0.6, edgecolor="k", zorder=3)
    m = dismessa & np.isfinite(lat) & np.isfinite(lon)          # x piccola e sottile sopra il marker
    ax.scatter(lon[m], lat[m], marker="x", c="k", s=25, linewidth=0.6, zorder=5)
    leg_colori = [Patch(facecolor=c[2], edgecolor="k", label=f"{c[1]} ({(classe == i).sum()})")
                  for i, c in enumerate(CLASSI_ANNI)]
    leg_forme = [Line2D([], [], marker=f, linestyle="", markerfacecolor="lightgray", markeredgecolor="k",
                        color="gray", label=f"{d} ({(insieme == k).sum()})")
                 for k, (f, d) in SET_VARIABILI.items()]
    leg_forme.append(Line2D([], [], marker="x", linestyle="", color="k", markersize=5, markeredgewidth=0.6,
                            label=f"dismessa: nessun dato negli ultimi {ultimi_anni} anni ({dismessa.sum()})"))
    l1 = ax.legend(handles=leg_colori, title="Anni di serie", loc="upper left", fontsize=8)
    ax.add_artist(l1)
    ax.legend(handles=leg_forme, title="Variabili (tutti gli anni del cubo)", loc="lower left", fontsize=8)
    ax.set_title(f"Disponibilità dei dati (n={S} stazioni)")

    per_stazione = pd.DataFrame({"anni_serie": anni_serie.round(1), "insieme": insieme, "dismessa": dismessa},
                               index=cubo.cod_stazione)
    return fig, per_stazione


def plot_profilo_mensile(cubo, variabile, stazioni, ax, frac_min, n_min, evidenzia_anni, titolo):
    """Una figura del profilo mensile. Argomenti: vedi Cubo.profilo_mensile."""
    import warnings

    spec = leggi_specifica(variabile)
    anni, v = mensile_per_anno(cubo, variabile, frac_min, stazioni)       # (Y, 12, S)
    con_dato = np.isfinite(v).any(axis=(1, 2))
    anni, v = anni[con_dato], v[con_dato]
    if len(anni) == 0:
        raise ValueError(f"Nessun dato valido per '{variabile}' nelle stazioni scelte")

    # valori disponibili per mese (anni x stazioni) e stazioni che hanno almeno un dato
    n = np.isfinite(v).sum(axis=(0, 2))                                   # (12,)
    con_dato_st = np.isfinite(v).any(axis=(0, 1))                         # (S,)
    n_stazioni = int(con_dato_st.sum())
    if n_stazioni == 1:
        cod = int(cubo.cod_stazione[cubo.indice_stazione(stazioni)][con_dato_st][0])
        quali = f"stazione {cod}"
    else:
        quali = f"{n_stazioni} stazioni unite"

    with warnings.catch_warnings():             # mesi senza nessuna stazione: NaN, senza avvisi
        warnings.simplefilter("ignore")
        per_anno = np.nanmedian(v, axis=2)                                # (Y, 12)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(12)

    if n.max() >= n_min:
        # abbastanza valori per mese: mediana e percentili (anni e/o stazioni uniti)
        st = statistiche_profilo_mensile(cubo, variabile, stazioni, frac_min, n_min)
        ax.plot(x, st["p50"], color="darkgray", label="Mediana", linewidth=3)
        ax.fill_between(x, st["p25"], st["p75"], color="gray", alpha=0.5, label="25–75 Percentile")
        ax.fill_between(x, st["p10"], st["p90"], color="lightgray", alpha=0.5, label="10–90 Percentile")
        periodo = (f"{len(anni)} anni uniti ({anni[0]}-{anni[-1]})" if len(anni) > 1
                   else f"anno {anni[0]}")
        dettaglio = f"{quali}, {periodo}, n per mese: {int(st['n'].min())}-{int(st['n'].max())}"

        # anni evidenziati sopra le bande
        evid = [] if evidenzia_anni is None else list(evidenzia_anni)
        if len(evid) > MAX_EVIDENZIATI:
            print(f"Attenzione: evidenzia_anni accetta al massimo {MAX_EVIDENZIATI} anni, "
                  f"uso {evid[:MAX_EVIDENZIATI]}")
            evid = evid[:MAX_EVIDENZIATI]
        for a, colore in zip(evid, ["tab:red", "tab:green", "tab:orange"]):
            if a not in anni:
                print(f"Attenzione: evidenzia_anni, anno {a} senza dati: saltato")
                continue
            ax.plot(x, per_anno[list(anni).index(a)], color=colore, lw=1.8, marker="o", ms=3,
                    label=str(a))
    else:
        # pochi valori per mese: una linea per anno (con piu' stazioni, mediana tra le stazioni)
        for a, y in zip(anni, per_anno):
            ax.plot(x, y, marker="o", ms=4, lw=1.5, label=str(a))
        dettaglio = f"{quali}, un anno per linea"

    ax.set_xticks(x, MESI)
    tipo = "cumulato mensile" if spec.aggregazione == "somma" else f"{spec.aggregazione} mensile"
    ax.set_ylabel(f"{tipo} [{spec.unita}]")
    ax.set_title(titolo or f"{variabile}\n{dettaglio}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    return ax.figure


# ====================================================================================
# FIGURE SUI BUCHI (A, B, C, D). I buchi di bordo (prima del primo dato, dopo l'ultimo) sono
# esclusi in B, C e D; in A si vedono perche' la figura serve anche a quello.
# ====================================================================================
VARIABILI_BUCHI = ["Temperatura media oraria a 2 m", "Precipitazione oraria",
                   "Umidità relativa aria a 2 m media oraria", "Radiazione totale oraria",
                   "Velocità del vento a 2 m media scalare oraria", "Eliofania oraria",
                   "Bagnatura fogliare oraria"]


def _breve(nome):
    return nome.replace(" media oraria", "").replace(" oraria", "")


def plot_mancanti_mensili(cubo, variabile, ax=None):
    """Fig. A. Righe = stazioni (ordinate per data del primo dato), colonne = mesi,
    colore = % di ore senza dato nel mese. Si vedono bordi, guasti lunghi e periodi critici.
    Le stazioni che non hanno mai misurato la variabile non sono disegnate."""
    x = np.isnan(cubo.dati[:, cubo.indice_variabile(variabile), :])         # (T, S) True = manca
    con_dato = ~x.all(axis=0)
    x, codici = x[:, con_dato], cubo.cod_stazione[con_dato]
    ordine = np.argsort((~x).argmax(axis=0), kind="stable")                  # primo dato piu' vecchio in alto

    mesi, inv = np.unique(cubo.tempi.astype("datetime64[M]"), return_inverse=True)
    pct = 100 * np.array([x[inv == m].mean(axis=0) for m in range(len(mesi))]).T       # (S, mesi)
    anno0 = 1970 + mesi[0].astype(int) / 12
    anno1 = 1970 + (mesi[-1].astype(int) + 1) / 12

    if ax is None:
        ax = plt.subplots(figsize=(11, 8))[1]
    im = ax.imshow(pct[ordine], aspect="auto", cmap="Reds", vmin=0, vmax=100, interpolation="nearest",
                   extent=[anno0, anno1, len(codici), 0])
    ax.set_yticks(np.arange(len(codici)) + 0.5)
    ax.set_yticklabels(codici[ordine], fontsize=4)
    ax.set_xlabel("Anno")
    ax.set_ylabel("Stazione (dalla serie più vecchia)")
    ax.set_title(f"{variabile}: % di ore senza dato per mese ({len(codici)} stazioni)")
    ax.figure.colorbar(im, ax=ax, label="% ore mancanti")
    return ax.figure


def plot_tipi_buchi(cubo, variabili=VARIABILI_BUCHI, risultati=None):
    """Fig. B. Righe = variabili, colonne = classi di lunghezza del buco.
    Pannello 1: % dei buchi. Pannello 2: % delle ore perse.
    risultati: dict di ams.analisi_buchi_stratificata (evita di rifare il calcolo); None = lo calcola."""
    import pandas as pd

    n_buchi, n_ore = [], []
    for v in variabili:
        buchi = elenco_buchi(cubo, v)[0] if risultati is None else risultati.get(v, pd.DataFrame())
        if buchi.empty:
            n_buchi.append(np.full(len(ETICHETTE_LUNGHEZZA), np.nan))
            n_ore.append(np.full(len(ETICHETTE_LUNGHEZZA), np.nan))
            continue
        per_classe = buchi.groupby("classe", observed=False).lunghezza
        n_buchi.append(per_classe.size().to_numpy())
        n_ore.append(per_classe.sum().to_numpy())
    pct_buchi = 100 * np.array(n_buchi) / np.array(n_buchi).sum(axis=1, keepdims=True)
    pct_ore = 100 * np.array(n_ore) / np.array(n_ore).sum(axis=1, keepdims=True)

    fig, assi = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, tab, titolo in zip(assi, [pct_buchi, pct_ore], ["% dei buchi", "% delle ore perse"]):
        ax.imshow(tab, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                if np.isfinite(tab[i, j]):
                    ax.text(j, i, f"{tab[i, j]:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if tab[i, j] > 50 else "black")
        ax.set_xticks(range(len(ETICHETTE_LUNGHEZZA)))
        ax.set_xticklabels(ETICHETTE_LUNGHEZZA)
        ax.set_xlabel("Lunghezza del buco")
        ax.set_title(titolo)
    assi[0].set_yticks(range(len(variabili)))
    assi[0].set_yticklabels([_breve(v) for v in variabili])
    fig.suptitle("Tipi di buchi (solo buchi interni)")
    fig.tight_layout()
    return fig


def plot_ora_mese(cubo, variabili=VARIABILI_BUCHI):
    """Fig. C. Un pannello per variabile: x = ora UTC (0-23), y = mese, colore = % di ore senza dato
    diviso la % media della variabile su tutto il dataset (1 = nella media, 2 = il doppio).
    Conta le ore coperte dal buco, non l'ora di inizio. Solo buchi interni."""
    from matplotlib.colors import TwoSlopeNorm

    T = len(cubo.tempi)
    ora = cubo.tempi.astype("datetime64[h]").astype(np.int64) % 24
    mese = cubo.tempi.astype("datetime64[M]").astype(np.int64) % 12
    cella = mese * 24 + ora                                                  # 0..287

    nr = (len(variabili) + 3) // 4
    fig, assi = plt.subplots(nr, 4, figsize=(15, 3.2 * nr), sharex=True, sharey=True, squeeze=False)
    norma = TwoSlopeNorm(vcenter=1, vmin=0, vmax=3)
    for ax, v in zip(assi.ravel(), variabili):
        ok = np.isfinite(cubo.dati[:, cubo.indice_variabile(v), :])          # (T, S)
        primo, ultimo = ok.argmax(axis=0), T - ok[::-1].argmax(axis=0)
        t = np.arange(T)[:, None]
        interno = (t >= primo) & (t < ultimo) & ok.any(axis=0)               # tra primo e ultimo dato
        mancanti = np.bincount(cella, (interno & ~ok).sum(axis=1), 288).reshape(12, 24)
        osservate = np.bincount(cella, interno.sum(axis=1), 288).reshape(12, 24)
        media = mancanti.sum() / osservate.sum()
        rel = mancanti / np.maximum(osservate, 1) / media
        im = ax.imshow(rel, cmap="RdBu_r", norm=norma, aspect="auto")
        ax.set_title(f"{_breve(v)}\n(media {100 * media:.1f}% mancante)", fontsize=9)
    for ax in assi.ravel()[len(variabili):]:
        ax.axis("off")
    for ax in assi[:, 0]:
        ax.set_yticks(range(12))
        ax.set_yticklabels(MESI, fontsize=8)
    for ax in assi[-1]:
        ax.set_xlabel("Ora UTC")
    fig.colorbar(im, ax=assi, label="% mancante / % mancante medio (tagliato a 3)")
    return fig


def plot_concentrazione_stazioni(cubo, variabili=VARIABILI_BUCHI, risultati=None, ax=None):
    """Fig. D. x = % di stazioni (dalla peggiore), y = % cumulata delle ore perse nei buchi interni.
    Una linea per variabile; le stazioni contate sono quelle che hanno almeno un dato della variabile.
    Piu' la curva sta sopra la diagonale, piu' poche stazioni pesano.
    risultati: dict di ams.analisi_buchi_stratificata; None = lo calcola."""
    import pandas as pd

    if ax is None:
        ax = plt.subplots(figsize=(6.5, 6))[1]
    for v in variabili:
        buchi = elenco_buchi(cubo, v)[0] if risultati is None else risultati.get(v, pd.DataFrame())
        if buchi.empty:
            continue
        n = np.isfinite(cubo.dati[:, cubo.indice_variabile(v), :]).any(axis=0).sum()
        perse = np.sort(buchi.groupby("stazione").lunghezza.sum().to_numpy())[::-1]
        perse = np.r_[perse, np.zeros(n - len(perse))]                       # stazioni senza buchi
        ax.plot(100 * np.arange(n + 1) / n, np.r_[0, 100 * perse.cumsum() / perse.sum()], label=_breve(v))
    ax.plot([0, 100], [0, 100], "k:", linewidth=0.8, label="tutte uguali")
    ax.set_xlabel("% di stazioni (dalla peggiore)")
    ax.set_ylabel("% cumulata delle ore perse")
    ax.set_title("Quanto pesano poche stazioni")
    ax.grid(linewidth=0.3, color="0.6", linestyle=":")
    ax.legend(fontsize=8)
    return ax.figure
