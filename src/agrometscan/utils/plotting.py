"""Grafica: separata dal calcolo. Le funzioni ricevono il Cubo e restituiscono la Figure."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ..catalog import leggi_specifica
from .aggregation import mensile_per_anno
from .statistics import statistiche_profilo_mensile

# shapefile del Lazio (EPSG:4326) distribuito con la libreria
SHAPE_LAZIO = Path(__file__).parent.parent / "shapefiles" / "lazio.shp"

MAX_FIGURE      = 5   # figure massime di Cubo.profilo_mensile con unisci_stazioni=False
MAX_EVIDENZIATI = 3   # anni evidenziabili sopra le bande percentili

MESI = ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu", "Lug", "Ago", "Set", "Ott", "Nov", "Dic"]


def plot_mappa_stazioni(cubo, shapefile=None, stazioni=None, ax=None, etichette=True,
                        margine=0.2, dimensione_font=7):
    """Mappa della regione con le stazioni Arsial (punti rossi) e il loro codice.

    cubo            : Cubo da cui leggere codici e coordinate (cubo.meta['lat'], ['lon'])
    shapefile       : percorso di un .shp in EPSG:4326 (default: lazio.shp della libreria)
    stazioni        : lista dei codici stazione Arsial da mappare; None = tutte
    ax              : assi matplotlib su cui disegnare; None = crea una nuova figura
    etichette       : True scrive accanto a ogni punto il codice stazione
    margine         : gradi di spazio attorno al contorno della regione
    dimensione_font : dimensione del testo delle etichette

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
    ax.scatter(lon, lat, s=18, c="tab:red", edgecolor="k", linewidth=0.4, zorder=3)
    if etichette:
        for c, la, lo in zip(codici, lat, lon):
            ax.annotate(str(int(c)), (lo, la), xytext=(3, 3), textcoords="offset points",
                        fontsize=dimensione_font, zorder=4)

    ax.grid(linewidth=0.3, color="0.6", linestyle=":")
    ax.set_xlabel("Longitudine [°E]")
    ax.set_ylabel("Latitudine [°N]")
    ax.set_title(f"Stazioni Arsial (n={len(codici)})")
    return fig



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
