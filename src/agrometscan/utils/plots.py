"""Grafica: separata dal calcolo. Le funzioni ricevono il Cube e restituiscono la Figure."""
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader

from .aggregate import monthly_by_year
from ..catalog import get_spec

MESI = ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu", "Lug", "Ago", "Set", "Ott", "Nov", "Dic"]


def plot_station_map(cube, shapefile, stations=None, ax=None, label=True,
                     margin=0.2, fontsize=7):
    """Regione (shapefile, EPSG:4326) + stazioni con etichetta = codice stazione."""
    if "lat" not in cube.meta or "lon" not in cube.meta:
        raise ValueError("Il cubo non ha metadati lat/lon")
    idx = cube.station_index(stations)
    lat, lon, codes = cube.meta["lat"][idx], cube.meta["lon"][idx], cube.stations[idx]
    bad = ~(np.isfinite(lat) & np.isfinite(lon))
    if bad.any():
        print(f"Attenzione: {bad.sum()} stazioni senza coordinate, escluse: {codes[bad].tolist()}")
        lat, lon, codes = lat[~bad], lon[~bad], codes[~bad]

    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = plt.axes(projection=ccrs.PlateCarree())
    else:
        fig = ax.figure

    geoms = list(shpreader.Reader(shapefile).geometries())
    ax.add_geometries(geoms, crs=ccrs.PlateCarree(), facecolor="#eef2ea",
                      edgecolor="0.3", linewidth=0.8)
    x0, y0, x1, y1 = (min(g.bounds[0] for g in geoms), min(g.bounds[1] for g in geoms),
                      max(g.bounds[2] for g in geoms), max(g.bounds[3] for g in geoms))
    ax.set_extent([x0 - margin, x1 + margin, y0 - margin, y1 + margin], crs=ccrs.PlateCarree())
    ax.scatter(lon, lat, s=18, c="tab:red", edgecolor="k", linewidth=0.4,
               transform=ccrs.PlateCarree(), zorder=3)
    if label:
        for c, la, lo in zip(codes, lat, lon):
            ax.annotate(str(int(c)), (lo, la), xytext=(3, 3), textcoords="offset points",
                        fontsize=fontsize, transform=ccrs.PlateCarree(), zorder=4)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.6", linestyle=":")
    gl.top_labels = gl.right_labels = False
    ax.set_title(f"Stazioni Arsial (n={len(codes)})")
    return fig


def monthly_profile_stats(cube, var, stations=None, min_frac=0.8, min_n=10):
    """Statistiche per mese con POOLING di anni x stazioni.

    Ritorna dict con 'p10','p25','p50','p75','p90','n' (12,) ; i percentili sono
    NaN dove i dati poolati sono meno di min_n.
    """
    _, v = monthly_by_year(cube, var, min_frac, stations)   # (Y, 12, S)
    pooled = v.transpose(1, 0, 2).reshape(12, -1)           # (12, Y*S)
    n = np.isfinite(pooled).sum(axis=1)
    out = {"n": n}
    qs = {"p10": 10, "p25": 25, "p50": 50, "p75": 75, "p90": 90}
    for k, q in qs.items():
        with np.errstate(all="ignore"):
            r = np.nanpercentile(pooled, q, axis=1) if pooled.size else np.full(12, np.nan)
        out[k] = np.where(n >= min_n, r, np.nan)
    return out


def plot_monthly_profile(cube, var, stations=None, ax=None, min_frac=0.8, min_n=10,
                         label=None):
    """Profilo mensile: mediana, IQR (25-75), 10-90 percentile.

    var non cumulabile (temperatura...) -> media mensile; cumulabile (prec, ETo) ->
    cumulato mensile (regola dal catalogo). Più stazioni = pooling dei dati.
    """
    spec = get_spec(var)
    st = monthly_profile_stats(cube, var, stations, min_frac, min_n)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(12)
    ax.fill_between(x, st["p10"], st["p90"], color="tab:blue", alpha=0.18, label="10-90 percentile")
    ax.fill_between(x, st["p25"], st["p75"], color="tab:blue", alpha=0.35, label="IQR (25-75)")
    ax.plot(x, st["p50"], color="tab:blue", lw=2, marker="o", ms=4, label="Mediana")
    ax.set_xticks(x, MESI)
    kind = "cumulato mensile" if spec.agg == "sum" else f"{spec.agg} mensile"
    ax.set_ylabel(f"{kind} [{spec.unit}]")
    nst = len(cube.stations) if stations is None else len(np.atleast_1d(stations))
    nmin, nmax = int(st["n"].min()), int(st["n"].max())
    ax.set_title(label or f"{var}\n{nst} stazione/i, n per mese: {nmin}-{nmax}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    return ax.figure
