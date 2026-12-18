# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Confronto tra le stazioni e un dataset esterno su griglia (ERA5-Land, Berkeley Earth, BIGBANG, ...).

Prima si porta il dataset sugli assi delle stazioni, poi si chiamano queste funzioni, una per tabella o figura.

Convenzioni
  o, s   : stazioni (osservato) e dataset di riferimento, array (T, S) con gli stessi NaN (vedi coppie / allinea)
  celle  : DataFrame cod_st, cella, distanza_km, quota_cella, dislivello (quota stazione - quota cella)
  metr   : {variabile: DataFrame di metriche()} ; breve: {variabile: nome corto}
  nome   : nome del dataset di riferimento nelle etichette (es. "ERA5-Land")
"""
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from ..catalog import leggi_specifica
from ..core import Cubo
from .aggregation import aggrega
from .sintetico import celle_vicine, era5_orario

TOLL = 1e-3       # gradi: le coordinate E-OBS sono spostate di 0.00014, con meno si perdono 3 dei 4 punti ERA5-Land ai bordi
GRUPPI_ESTREMI = (("peggiori", "nsmallest", "tab:orange"), ("migliori", "nlargest", "tab:blue"))


# ====================================================================================
# dati: dataset esterno sugli assi delle stazioni
# ====================================================================================
def quota_standard(sp_hpa):
    """Quota (m) dalla pressione al suolo (hPa) con l'atmosfera standard."""
    return 44331 * (1 - (sp_hpa / 1013.25) ** (1 / 5.256))


def quota_celle_da_era5(lat_c, lon_c, passo, dir_era5, anno):
    """Quota media (m) delle celle di terra ERA5-Land che cadono dentro ogni cella (lat_c, lon_c) di lato `passo` gradi.
    La quota ERA5-Land e' stimata dalla pressione media dell'anno. NaN se nessuna cella ERA5-Land cade dentro."""
    with xr.open_dataset(f"{dir_era5}/{anno}.nc") as d:
        la, lo = d["latitude"].values, d["longitude"].values
        q = quota_standard(d["sp"].mean("time").values / 100)                 # NaN in mare
    out = np.full(len(lat_c), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                       # cella tutta in mare: NaN
        for k, (a, b) in enumerate(zip(lat_c, lon_c)):
            ri, co = np.abs(la - a) <= passo / 2 + TOLL, np.abs(lo - b) <= passo / 2 + TOLL
            if ri.any() and co.any():
                out[k] = np.nanmean(q[np.ix_(ri, co)])
    return out


def era5_come_cubo(cubo, dir_era5, anni, variabili):
    """ERA5-Land nelle celle di terra piu' vicine, sugli stessi assi di `cubo` (timestamp a inizio ora).
    variabili: nomi del cubo ricavabili da ERA5 (vedi era5_orario).
    Ritorna (era, celle): era = Cubo; celle = DataFrame con distanza e quota della cella (stimata dalla pressione)."""
    with xr.open_dataset(f"{dir_era5}/{anni[0]}.nc") as d:
        la, lo = d["latitude"].values, d["longitude"].values
        terra = np.isfinite(d["t2m"].isel(time=0).values)
        sp = d["sp"].mean("time").values / 100
    ok = np.isfinite(cubo.meta["lat"]) & np.isfinite(cubo.meta["lon"])     # stazioni senza coordinate: restano NaN
    ri, co, dist = celle_vicine(cubo.meta["lat"][ok], cubo.meta["lon"][ok], la, lo, terra)
    quota = quota_standard(sp[ri, co])                                       # atmosfera standard

    dati = np.full((len(cubo.tempi), len(variabili), len(cubo.cod_stazione)), np.nan, dtype=np.float32)
    for anno in anni:
        tempi, valori = era5_orario(dir_era5, anno, ri, co)
        _, i_cubo, i_era = np.intersect1d(cubo.tempi, tempi.astype("datetime64[ns]"), return_indices=True)
        for k, v in enumerate(variabili):
            dati[np.ix_(i_cubo, [k], np.where(ok)[0])] = valori[v][i_era][:, None, :]
        print(f"ERA5-Land {anno}", flush=True)
    celle = pd.DataFrame({"cod_st": cubo.cod_stazione[ok], "cella": ri * len(lo) + co, "distanza_km": dist,
                          "quota_cella": quota, "dislivello": cubo.meta["alt"][ok] - quota})
    return Cubo(dati, cubo.tempi, variabili, cubo.cod_stazione, attributi={"anni": anni}), celle


def leggi_berkeley(file, anni):
    """File originale Berkeley Earth mensile (anomalia + climatologia 1951-1980, tempo in anni decimali a meta' mese).
    Ritorna un Dataset con t2m assoluta (gradi C), solo gli anni chiesti, e land_mask."""
    with xr.open_dataset(file, decode_times=False) as d:
        t = d["time"].values
        anno = np.floor(t).astype(int)
        mese = np.round((t - anno) * 12 + 0.5).astype(int)                   # 1750.0417 = gennaio 1750
        if mese.min() < 1 or mese.max() > 12 or not np.all(np.diff(anno * 12 + mese) == 1):
            raise ValueError(f"asse temporale inatteso in {file}")
        i = np.flatnonzero((anno >= min(anni)) & (anno <= max(anni)))
        t2m = d["temperature"].isel(time=i).values + d["climatology"].values[mese[i] - 1]
        return xr.Dataset({"t2m": (("time", "latitude", "longitude"), t2m),
                           "land_mask": (("latitude", "longitude"), d["land_mask"].values)},
                          coords={"time": pd.to_datetime({"year": anno[i], "month": mese[i], "day": 1}).values,
                                  "latitude": d["latitude"].values, "longitude": d["longitude"].values})


def griglia_mensile_come_stazioni(cubo, file, variabile, anni, nome_lat="lat", nome_lon="lon", terra=None,
                                  dir_era5=None):
    """Dataset mensile su griglia regolare nella cella di terra piu' vicina a ogni stazione.

    file    : percorso del NetCDF, oppure un Dataset gia' aperto (es. da leggi_berkeley)
    terra   : (lat, lon) bool; default = celle con almeno un valore negli anni scelti
    dir_era5: cartella ERA5-Land orario, solo per stimare la quota delle celle (senza: dislivello NaN)
    Ritorna (mesi datetime64[M] (M,), valori (M, S) float64, celle). Stazioni senza coordinate: NaN e fuori da celle."""
    with (file if isinstance(file, xr.Dataset) else xr.open_dataset(file)) as d:
        x = d[variabile].sel(time=slice(f"{min(anni)}-01-01", f"{max(anni)}-12-31"))
        la, lo = d[nome_lat].values, d[nome_lon].values
        mesi = x["time"].values.astype("datetime64[M]")
        vals = x.values.astype(float)
    if terra is None:
        terra = np.isfinite(vals).any(0)
    st = np.isfinite(cubo.meta["lat"]) & np.isfinite(cubo.meta["lon"])
    ri, co, dist = celle_vicine(cubo.meta["lat"][st], cubo.meta["lon"][st], la, lo, terra)
    valori = np.full((len(mesi), len(cubo.cod_stazione)), np.nan)
    valori[:, st] = vals[:, ri, co]
    if dir_era5 is not None:
        quota = quota_celle_da_era5(la[ri], lo[co], abs(la[1] - la[0]), dir_era5, min(anni))
    else:
        quota = np.full(st.sum(), np.nan)
    celle = pd.DataFrame({"cod_st": cubo.cod_stazione[st], "cella": ri * len(lo) + co, "distanza_km": dist,
                          "quota_cella": quota, "dislivello": cubo.meta["alt"][st] - quota})
    return mesi, valori, celle


def file_eobs(dir_eobs, sigla):
    return f"{dir_eobs}/{sigla}_lazio_0.1deg_v34.0e.nc"


def celle_eobs(cubo, anni, dir_eobs, dir_era5):
    """Cella di terra E-OBS piu' vicina a ogni stazione (griglia di tg, uguale per tutti i file).
    Terra = celle con almeno un valore nel primo anno. La quota della cella e' la media delle celle ERA5-Land che ci
    cadono dentro. Ritorna (st, ri, co, celle)."""
    with xr.open_dataset(file_eobs(dir_eobs, "tg")) as d:
        la, lo = d["latitude"].values, d["longitude"].values
        primo = d["tg"].sel(time=slice(f"{min(anni)}-01-01", f"{min(anni)}-12-31")).values
    terra = np.isfinite(primo).any(0)
    st = np.isfinite(cubo.meta["lat"]) & np.isfinite(cubo.meta["lon"])
    ri, co, dist = celle_vicine(cubo.meta["lat"][st], cubo.meta["lon"][st], la, lo, terra)
    quota = quota_celle_da_era5(la[ri], lo[co], abs(la[1] - la[0]), dir_era5, min(anni))
    celle = pd.DataFrame({"cod_st": cubo.cod_stazione[st], "cella": ri * len(lo) + co, "distanza_km": dist,
                          "quota_cella": quota, "dislivello": cubo.meta["alt"][st] - quota})
    return st, ri, co, celle


def eobs_alle_stazioni(sigla, st, ri, co, n_stazioni, anni, dir_eobs):
    """Serie giornaliera E-OBS nelle celle delle stazioni: legge solo quei punti. Ritorna (giorni datetime64[D], (G, S))."""
    with xr.open_dataset(file_eobs(dir_eobs, sigla)) as d:
        x = d[sigla].sel(time=slice(f"{min(anni)}-01-01", f"{max(anni)}-12-31"))
        punti = x.isel(latitude=xr.DataArray(ri, dims="st"), longitude=xr.DataArray(co, dims="st")).values
        giorni = x["time"].values.astype("datetime64[D]")
    valori = np.full((len(giorni), n_stazioni), np.nan)
    valori[:, st] = punti
    return giorni, valori


def riduci_al_mare(p, t, quota):
    """Pressione alla quota della stazione (hPa) -> livello del mare, con la temperatura della stazione (gradi C)."""
    with np.errstate(all="ignore"):
        return p * (1 - 0.0065 * quota / (t + 0.0065 * quota + 273.15)) ** -5.257


def porta_in_quota(p_mare, t, quota):
    """Inverso di riduci_al_mare: pressione al livello del mare (hPa) -> quota della stazione."""
    return p_mare / riduci_al_mare(1.0, t, quota)


def mensile(cubo, variabile, x, frac_min=0.8, riporta_al_mese=False):
    """Aggrega x (T, S) al mese con aggrega (regole di copertura della libreria). Ritorna (mesi datetime64[M], (M, S)).
    riporta_al_mese: divide per la frazione di ore valide, cioe' stima il totale del mese intero. Serve per le
    somme (pioggia) confrontate con un dataset mensile completo; non serve quando o e s hanno gli stessi buchi."""
    c = Cubo(x[:, None, :], cubo.tempi, [variabile], cubo.cod_stazione)
    mesi, v, frac = aggrega(c, variabile, "M", frac_min=frac_min)
    if riporta_al_mese:
        with np.errstate(all="ignore"):
            v = v / frac
    return mesi, v


def giornaliero(cubo, variabile, x, frac_min=0.8):
    """Aggrega x (T, S) al giorno con aggrega (regole di copertura della libreria). frac_min=1: solo giorni di 24 ore."""
    c = Cubo(x[:, None, :], cubo.tempi, [variabile], cubo.cod_stazione)
    giorni, v, _ = aggrega(c, variabile, "D", frac_min=frac_min)
    return giorni, v


def al_mese(x, giorni, frac_min, somma):
    """Da giornaliero a mensile: media dei giorni validi; per la pioggia il totale riportato al mese intero (media x giorni
    del mese). Mese tenuto se ha almeno frac_min dei giorni. Tmax e Tmin: media delle massime e delle minime del giorno."""
    mesi, inizio = np.unique(giorni.astype("datetime64[M]"), return_index=True)
    quanti = np.diff(np.append(inizio, len(giorni)))[:, None]
    ok = np.isfinite(x)
    n = np.add.reduceat(ok, inizio, axis=0, dtype=float)
    with np.errstate(all="ignore"):
        media = np.add.reduceat(np.where(ok, x, 0.0), inizio, axis=0) / n
    return mesi, np.where(n / quanti >= frac_min - 1e-9, media * (quanti if somma else 1), np.nan)


def coppie(cubo, rif, variabile):
    """(oss, sim) (T, S) float64 da due Cubi con gli stessi assi, con NaN in entrambe dove manca una delle due."""
    o, s = cubo.estrai(variabile).astype(float), rif.estrai(variabile).astype(float)
    manca = ~np.isfinite(o + s)
    o[manca] = s[manca] = np.nan
    return o, s


def allinea(tempi_o, o, tempi_s, s):
    """Tiene i periodi comuni e mette NaN in entrambe dove manca una delle due. Ritorna (tempi, o, s)."""
    comuni, io, is_ = np.intersect1d(tempi_o, tempi_s, return_indices=True)
    o, s = o[io].astype(float), s[is_].astype(float)
    manca = ~np.isfinite(o + s)
    o[manca] = s[manca] = np.nan
    return comuni, o, s


# ====================================================================================
# metriche
# ====================================================================================
def togli_ciclo(x, gruppi):
    """Anomalie: x meno la media di ogni gruppo (es. mese-ora), per stazione."""
    tab = pd.DataFrame(x)
    return (tab - tab.groupby(gruppi).transform("mean")).to_numpy()


def corr_colonne(a, b, n_min=100):
    """Correlazione di Pearson colonna per colonna (stessi NaN in a e b). NaN se meno di n_min coppie o serie costante."""
    n = np.isfinite(a).sum(0)
    with np.errstate(all="ignore"):
        a, b = a - np.nansum(a, 0) / n, b - np.nansum(b, 0) / n
        r = np.nansum(a * b, 0) / np.sqrt(np.nansum(a ** 2, 0) * np.nansum(b ** 2, 0))
    return np.where(n >= n_min, r, np.nan)


def metriche(o, s, gruppi, codici, n_min=100):
    """Una riga per stazione: n, r, r_anom (senza ciclo), bias (riferimento - stazione), rmse."""
    n = np.isfinite(o).sum(0)
    with np.errstate(all="ignore"):
        bias = np.nansum(s - o, 0) / n
        rmse = np.sqrt(np.nansum((s - o) ** 2, 0) / n)
    tab = pd.DataFrame({"cod_st": codici, "n": n, "r": corr_colonne(o, s, n_min),
                        "r_anom": corr_colonne(togli_ciclo(o, gruppi), togli_ciclo(s, gruppi), n_min),
                        "bias": bias, "rmse": rmse})
    return tab[tab["n"] >= n_min].reset_index(drop=True)


def riassunto(metr, breve):
    """Mediana tra stazioni per variabile, dalla migliore alla peggiore (r_anom)."""
    righe = {breve[v]: {"stazioni": len(t), **t[["r", "r_anom", "bias", "rmse"]].median()} for v, t in metr.items() if len(t)}
    return pd.DataFrame(righe).T.sort_values("r_anom", ascending=False).round(3)


def sfasamento(o, s, passi=range(-3, 4), n_min=100):
    """Correlazione mediana tra stazioni spostando il riferimento di k passi (ore, mesi, ...). Massimo a 0 = tempi
    allineati; k > 0: il riferimento e' in anticipo sulla stazione."""
    r = {}
    for k in passi:
        s_k = pd.DataFrame(s).shift(k).to_numpy()
        o_k = np.where(np.isfinite(s_k), o, np.nan)
        s_k = np.where(np.isfinite(o_k), s_k, np.nan)
        r[k] = np.nanmedian(corr_colonne(o_k, s_k, n_min))
    return pd.Series(r)


# ====================================================================================
# stazioni peggiori e migliori nel piano distanza - dislivello
# ====================================================================================
def kde_griglia(x, y, gx, gy, h):
    """Densita' gaussiana 2D di (x, y) sulla griglia gx (nx) x gy (ny), nucleo fisso h = (hx, hy). Ritorna (ny, nx), somma 1."""
    x, y = np.asarray(x, float)[:, None, None], np.asarray(y, float)[:, None, None]
    d = np.exp(-0.5 * (((gx[None, None, :] - x) / h[0]) ** 2 + ((gy[None, :, None] - y) / h[1]) ** 2)).sum(0)
    return d / d.sum()


def livelli_hdr(d, frazioni):
    """Soglie di densita' che racchiudono le frazioni date della massa (regioni di massima densita'), in ordine crescente."""
    v = np.sort(d.ravel())[::-1]
    cum = np.cumsum(v)
    return sorted(v[np.searchsorted(cum, f)] for f in frazioni)


def _con_celle(tab, celle):
    """Metriche + celle, |dislivello|, solo stazioni con r_anom, distanza e dislivello."""
    tab = tab.dropna(subset=["r_anom"]).merge(celle, on="cod_st")
    tab["dislivello"] = tab["dislivello"].abs()                              # conta quanto, non il segno
    return tab.dropna(subset=["distanza_km", "dislivello"])


def stampa_peggiori(metr, celle, breve, n):
    """Le n stazioni con r_anom piu' basso, per variabile."""
    for v, tab in metr.items():
        print(f"\n{breve[v]}: {n} stazioni peggiori")
        print(tab.merge(celle[["cod_st", "distanza_km", "dislivello"]], on="cod_st")
              .nsmallest(n, "r_anom").round(2).to_string(index=False))


def figura_estremi(metr, celle, breve, n, nome, scala):
    """Un riquadro per variabile: piano distanza dalla cella - |dislivello|. Sfondo grigio = tutte le stazioni con
    metriche (95, 80, 50% della densita'); isolinee 80% (sottile) e 50% (spessa) + punti per le n peggiori e migliori."""
    gx = np.linspace(0, celle["distanza_km"].max() * 1.1, 120)
    gy = np.linspace(0, celle["dislivello"].abs().max() + 50, 120)
    h = (0.15 * np.ptp(gx), 0.15 * np.ptp(gy))                              # larghezza del nucleo (x, y), fissa
    ncol = min(3, len(metr))
    nrig = -(-len(metr) // ncol)
    fig, assi = plt.subplots(nrig, ncol, figsize=(4.4 * ncol, 4 * nrig), sharex=True, sharey=True, squeeze=False)
    for ax, (v, tab) in zip(assi.flat, metr.items()):
        tab = _con_celle(tab, celle)
        d = kde_griglia(tab["distanza_km"], tab["dislivello"], gx, gy, h)
        ax.contourf(gx, gy, d, levels=livelli_hdr(d, (0.95, 0.8, 0.5)) + [np.inf], colors=["0.97", "0.93", "0.87"])
        for et, scelta, colore in GRUPPI_ESTREMI:
            g = getattr(tab, scelta)(n, "r_anom")
            d = kde_griglia(g["distanza_km"], g["dislivello"], gx, gy, h)
            ax.contour(gx, gy, d, levels=livelli_hdr(d, (0.8, 0.5)), colors=colore, linewidths=(0.8, 1.6))
            ax.scatter(g["distanza_km"], g["dislivello"], s=12, color=colore, label=f"{n} {et}")
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(f"{breve[v]} ({len(tab)} stazioni)")
    for ax in assi.flat[len(metr):]:
        ax.set_visible(False)
    for ax in assi[-1]: ax.set_xlabel(f"distanza dalla cella {nome} (km)")
    for ax in assi[:, 0]: ax.set_ylabel("|quota stazione - quota cella| (m)")
    assi[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"r_anom {scala}: isolinee 50% (spessa) e 80% (sottile)\nsfondo grigio = tutte le stazioni", fontsize=10)
    fig.tight_layout()
    return fig


def stat_estremi(metr, celle, breve, n):
    """Numeri della figura_estremi: per variabile mediane di distanza e |dislivello| (peggiori vs migliori, p di
    Mann-Whitney bilaterale) e Spearman tra r_anom e distanza / |dislivello| su tutte le stazioni. Stampa e ritorna."""
    from scipy.stats import mannwhitneyu, spearmanr
    righe = {}
    for v, tab in metr.items():
        tab = _con_celle(tab, celle)
        peg, mig = tab.nsmallest(n, "r_anom"), tab.nlargest(n, "r_anom")
        r = {"stazioni": len(tab), "sovrapposte": len(set(peg["cod_st"]) & set(mig["cod_st"]))}
        for col, et in (("distanza_km", "dist"), ("dislivello", "disl")):
            r[f"{et}_peg"], r[f"{et}_mig"] = peg[col].median(), mig[col].median()
            r[f"p_MW_{et}"] = mannwhitneyu(peg[col], mig[col]).pvalue
            r[f"rho_{et}"], r[f"p_rho_{et}"] = spearmanr(tab["r_anom"], tab[col])
        righe[breve[v]] = r
    stat = pd.DataFrame(righe).T
    print(f"\nPEGGIORI vs MIGLIORI ({n} + {n}): mediane, Mann-Whitney; Spearman su tutte le stazioni")
    print(stat.round({"dist_peg": 1, "dist_mig": 1, "disl_peg": 0, "disl_mig": 0, "rho_dist": 2, "rho_disl": 2,
                      "p_MW_dist": 3, "p_MW_disl": 3, "p_rho_dist": 3, "p_rho_disl": 3}).to_string())
    c = celle.dropna(subset=["distanza_km", "dislivello"])
    rho, p = spearmanr(c["distanza_km"], c["dislivello"].abs())
    print(f"\ndistanza e |dislivello| tra loro (tutte le stazioni): rho = {rho:.2f}, p = {p:.3f}")
    return stat


def figura_bias_dislivello(tab, celle, nome):
    """Bias di temperatura contro dislivello, con la retta attesa di 0.0065 gradi C per m
    (stazione piu' alta della cella = riferimento piu' caldo)."""
    tab = tab.merge(celle, on="cod_st").dropna(subset=["dislivello"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(tab["dislivello"], tab["bias"], s=18, color="k")
    x = np.array([tab["dislivello"].min(), tab["dislivello"].max()])
    ax.plot(x, 0.0065 * x, color="grey", lw=1, label="0.0065 °C/m")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set(xlabel="quota stazione - quota cella (m)", ylabel=f"bias temperatura ({nome} - stazione, °C)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


# ====================================================================================
# profili mensili
# ====================================================================================
def figura_profili_mensili(mensili, breve, nome, differenza=()):
    """mensili: {variabile: (mesi, o, s)} valori mensili per stazione, stessi NaN in o e s.
    Per ogni stazione media sugli anni -> climatologia; linea = mediana tra stazioni, banda = IQR.
    Riga 2: rif/stazioni per stazione; per le variabili in `differenza` (es. temperatura in gradi C) rif - stazioni."""
    k = len(mensili)
    fig, assi = plt.subplots(2, k, figsize=(max(5.0, 3.5 * k), 6.5), sharex=True, squeeze=False)
    for j, (v, (mesi, o, s)) in enumerate(mensili.items()):
        mese = pd.DatetimeIndex(mesi).month
        clim = {"stazioni": pd.DataFrame(o).groupby(mese).mean(), nome: pd.DataFrame(s).groupby(mese).mean()}  # (12, S)
        spec = leggi_specifica(v)
        if v in differenza:
            conf, et_conf, rif = clim[nome] - clim["stazioni"], f"{nome} - stazioni ({spec.unita})", 0
        else:
            conf = (clim[nome] / clim["stazioni"]).replace([np.inf, -np.inf], np.nan)   # mese a zero in stazione: escluso
            et_conf, rif = f"{nome} / stazioni", 1
        for ax, tabelle in ((assi[0, j], ((clim["stazioni"], "k", "stazioni"), (clim[nome], "tab:red", nome))),
                            (assi[1, j], ((conf, "tab:red", et_conf),))):
            for tab, colore, et in tabelle:
                q = tab.quantile([0.25, 0.5, 0.75], axis=1).T
                ax.fill_between(q.index, q[0.25], q[0.75], color=colore, alpha=0.15, lw=0)
                ax.plot(q.index, q[0.5], color=colore, marker="o", ms=3, label=et)
        assi[0, j].set(title=f"{breve[v]} ({clim['stazioni'].notna().all().sum()} st. con tutti i mesi)",
                       ylabel=f"{spec.aggregazione} mensile ({spec.unita})")
        assi[1, j].axhline(rif, color="grey", lw=0.5)
        assi[1, j].set(ylabel=et_conf, xlabel="mese", xticks=range(1, 13))
    assi[0, 0].legend(frameon=False)
    fig.suptitle("profili mensili: mediana e IQR tra stazioni")
    fig.tight_layout()
    return fig


# ====================================================================================
# pioggia: sottostima o sovrastima?
# ====================================================================================
def bilancio_pioggia(scale, codici, n_min, nome):
    """scale: {nome scala: (a, b)} con a = stazioni, b = riferimento, (T, S). n_min: {nome scala: periodi minimi}.
    Per scala: rapporto dei totali con tutte le stazioni insieme e per stazione (mediana, IQR), quota di stazioni
    e di periodi piovosi con il riferimento sopra. Stampa e ritorna {nome scala: DataFrame per stazione}."""
    righe, per_stazione = {}, {}
    for scala, (a, b) in scale.items():
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = np.where(ok, a, np.nan), np.where(ok, b, np.nan)
        tieni = ok.sum(0) >= n_min[scala]
        tot_a, tot_b = np.nansum(a, 0)[tieni], np.nansum(b, 0)[tieni]
        rap = tot_b / tot_a
        piove = (a > 0) | (b > 0)                                            # periodi con pioggia in almeno uno
        righe[scala] = {"stazioni": tieni.sum(),
                        f"{nome}/stazioni tutte insieme": tot_b.sum() / tot_a.sum(),
                        f"{nome}/stazioni mediana st.": np.nanmedian(rap),
                        "q25": np.nanquantile(rap, 0.25), "q75": np.nanquantile(rap, 0.75),
                        f"% stazioni {nome} sopra": 100 * np.mean(tot_b > tot_a),
                        f"% periodi piovosi {nome} sopra": 100 * (b > a)[piove & tieni].mean()}
        per_stazione[scala] = pd.DataFrame({"cod_st": codici[tieni], "stazioni": tot_a, nome: tot_b,
                                            "rapporto": rap, "periodi": ok.sum(0)[tieni]})
    print(f"\nPIOGGIA: {nome} rispetto alle stazioni (totali sugli stessi periodi validi)")
    print(pd.DataFrame(righe).T.round(2).to_string())
    return per_stazione


def frequenza_pioggia(og, sg, soglia, nome):
    """Giornaliero: % giorni piovosi, intensita' media, 99o percentile e massimo (tutti i giorni-stazione insieme)."""
    ok = np.isfinite(og) & np.isfinite(sg)
    gb = {}
    for et, x in (("stazioni", og), (nome, sg)):
        v = x[ok]
        gb[et] = {f"% giorni >= {soglia} mm": 100 * np.mean(v >= soglia),
                  "intensita' media giorni piovosi (mm)": v[v >= soglia].mean(),
                  "99o percentile (mm)": np.quantile(v, 0.99),
                  "massimo (mm)": v.max()}
    print("\nGIORNALIERO: frequenza e intensita' (tutti i giorni-stazione validi insieme)")
    print(pd.DataFrame(gb).round(2).to_string())


def pioggia_per_mese(mesi, om, sm, nome):
    """Per mese dell'anno: mediane dei totali, rapporto complessivo e mediano tra stazioni, % stazioni con il riferimento sopra."""
    mese = pd.DatetimeIndex(mesi).month.values
    ok = np.isfinite(om) & np.isfinite(sm)
    pm = {}
    for m in range(1, 13):
        a, b = np.where(ok[mese == m], om[mese == m], np.nan), np.where(ok[mese == m], sm[mese == m], np.nan)
        with np.errstate(all="ignore"):
            rap = np.nansum(b, 0) / np.nansum(a, 0)
        rap = rap[np.isfinite(rap) & (ok[mese == m].sum(0) > 0)]
        pm[m] = {"stazioni mediana (mm)": np.nanmedian(a), f"{nome} mediana (mm)": np.nanmedian(b),
                 f"{nome}/stazioni tutte insieme": np.nansum(b) / np.nansum(a),
                 f"{nome}/stazioni mediana st.": np.median(rap), f"% stazioni {nome} sopra": 100 * np.mean(rap > 1)}
    print("\nMENSILE per mese dell'anno (mesi-stazione validi)")
    print(pd.DataFrame(pm).T.round(2).to_string())


def stampa_stazioni_estreme(ps, celle, nome, scala, n=10):
    """Le n stazioni con rapporto rif/stazioni piu' basso e piu' alto, con il peso sul totale delle stazioni."""
    ps = ps.merge(celle[["cod_st", "dislivello"]], on="cod_st", how="left")
    ps["peso_su_stazioni_%"] = 100 * ps["stazioni"] / ps["stazioni"].sum()
    print(f"\n{scala.upper()}: {n} stazioni con rapporto {nome}/stazioni piu' basso (stazione molto piu' piovosa di {nome})")
    print(ps.nsmallest(n, "rapporto").round(2).to_string(index=False))
    print(f"\n... e {n} con rapporto piu' alto")
    print(ps.nlargest(n, "rapporto").round(2).to_string(index=False))


def scatter_totali(ps, celle, nome, periodi_anno):
    """Totali per stazione in mm/anno (totale / periodi validi * periodi_anno: 365.25 se giornaliero, 12 se mensile),
    stessi periodi per entrambi. Retta 1:1, pendenze OLS e Theil-Sen. Pendenza < 1 = il riferimento appiattisce le
    differenze tra stazioni. Colore = |dislivello|, etichette = codici delle 5 stazioni a rapporto piu' basso e piu' alto."""
    from scipy.stats import theilslopes
    ps = ps.merge(celle[["cod_st", "dislivello"]], on="cod_st", how="left")
    xa = ps["stazioni"] * periodi_anno / ps["periodi"]
    xe = ps[nome] * periodi_anno / ps["periodi"]
    pend, interc = np.polyfit(xa, xe, 1)
    ts = theilslopes(xe, xa)
    print(f"\nTOTALI PER STAZIONE (mm/anno, {len(ps)} stazioni)")
    print(f"pendenza OLS {pend:.2f}; Theil-Sen {ts.slope:.2f} (IC 95% {ts.low_slope:.2f}-{ts.high_slope:.2f})")
    print(f"variabilita' tra stazioni (dev. std / media): stazioni {xa.std() / xa.mean():.2f}, {nome} {xe.std() / xe.mean():.2f}")

    mappa = plt.get_cmap("viridis").copy(); mappa.set_bad("lightgrey")      # stazioni senza coordinate
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sc = ax.scatter(xa, xe, c=ps["dislivello"].abs(), cmap=mappa, s=20, plotnonfinite=True)
    fig.colorbar(sc, ax=ax, label="|quota stazione - quota cella| (m)")
    lim = np.array([min(xa.min(), xe.min()) * 0.9, max(xa.max(), xe.max()) * 1.05])
    ax.plot(lim, lim, color="grey", lw=1, label="1:1")
    ax.plot(lim, interc + pend * lim, color="tab:red", lw=1, label=f"OLS, pendenza {pend:.2f}")
    ax.plot(lim, ts.intercept + ts.slope * lim, color="tab:red", lw=1, ls="--", label=f"Theil-Sen, pendenza {ts.slope:.2f}")
    for i in pd.concat([ps.nsmallest(5, "rapporto"), ps.nlargest(5, "rapporto")]).index:
        ax.annotate(int(ps.loc[i, "cod_st"]), (xa[i], xe[i]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel="stazioni (mm/anno)", ylabel=f"{nome}, stessi periodi (mm/anno)",
           title="pioggia: totali per stazione")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def tabelle_mese_anno(mesi, om, sm, nome):
    """Tabelle mese x anno: rapporto complessivo, % stazioni con il riferimento sopra, mediane in mm."""
    anno, mese = pd.DatetimeIndex(mesi).year.values, pd.DatetimeIndex(mesi).month.values
    ok = np.isfinite(om) & np.isfinite(sm)
    righe = []
    for i in range(len(mesi)):
        a, b = om[i][ok[i]], sm[i][ok[i]]
        if len(a):
            righe.append({"anno": anno[i], "mese": mese[i], f"{nome}/stazioni": b.sum() / a.sum(),
                          f"% stazioni {nome} sopra": 100 * np.mean(b > a),
                          "stazioni mediana (mm)": np.median(a), f"{nome} mediana (mm)": np.median(b)})
    per_anno = pd.DataFrame(righe)
    for col, cifre in ((f"{nome}/stazioni", 2), (f"% stazioni {nome} sopra", 0), ("stazioni mediana (mm)", 1),
                       (f"{nome} mediana (mm)", 1)):
        print(f"\nMESE x ANNO: {col} (tutte le stazioni con il mese valido)")
        print(per_anno.pivot(index="mese", columns="anno", values=col).round(cifre).to_string())
    return per_anno
