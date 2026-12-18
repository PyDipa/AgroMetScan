# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cubo semisintetico: meteo ERA5-Land (dati pubblici) nel formato dei cubi della libreria, con buchi noti.

Serve a sviluppare e provare la libreria senza usare i dati delle stazioni:

    cubo = ams.carica_cubo()                                    # cubo vero, nella propria console
    ams.crea_cubo_sintetico(cubo, dir_era5="/percorso/era5")    # -> data/sintetico/cubi/meteo_<anno>.nc

Dal cubo vero si prendono SOLO codici stazione, posizioni (per scegliere la cella ERA5 piu' vicina) e anni.
Non si copiano valori, buchi, quote, province ne' coordinate: nel file vanno le coordinate della cella.

ERA5-Land: pioggia e radiazione orarie marcate a FINE ora (verificato sul ciclo della radiazione), variabili
istantanee all'ora esatta. Cubo: timestamp = INIZIO dell'ora. Quindi per l'ora t:
  cumulate = valore ERA5 in t+1;  medie = media degli istanti t e t+1.

Da ERA5: pioggia, radiazione, temperature, umidita', pressione, vento (velocita' e direzione).
STIMATE da queste, quindi buone per provare il codice ma non per studiare relazioni tra variabili:
  PAR = 0.45 x radiazione; eliofania da radiazione/Ra (Angstrom, FAO-56 eq. 35);
  bagnatura = 60 min se piove (> 0.1 mm) o umidita' >= 90%;
  direzione scalare = vettoriale; direzione prevalente = vettoriale in 8 settori; vento sfilato in km.
Restano NaN: suolo (non e' nei file ERA5 usati), livelli diga, durata della pioggia intensa.
"""
# DA FARE prima di mettere la libreria online (idea, da decidere): separare
#   - ERA5-Land (celle_vicine, era5_orario): modulo a parte, serve anche ai confronti con ERA5-Land
#   - buchi noti (elenco_difetti, applica_difetti): valgono per qualunque cubo
#   - cubo sintetico per l'utente: generato a caso con seed fisso, senza ERA5 ne' cubo vero
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ..catalog import VARIABILI_CUBO
from ..core import Cubo
from .data_io import leggi_percorsi
from .hourly_index import eto_fao56_oraria, riempi_notte_con_zero, VARIABILI_LUCE

ORIGINE = "sintetico ERA5-Land"
VAR_ERA5 = ["t2m", "d2m", "sp", "tp", "u10", "v10", "ssrd"]
VENTO_10_2 = 4.87 / np.log(67.8 * 10 - 5.42)     # da 10 a 2 m, FAO-56 eq. 47

PIOGGIA, RADIAZIONE = "Precipitazione oraria", "Radiazione totale oraria"
TMED, TMAX, TMIN = (f"Temperatura {x} oraria a 2 m" for x in ("media", "massima", "minima"))
UMIDITA = "Umidità relativa aria a 2 m media oraria"
PRESSIONE = "Pressione atmosferica media oraria alla quota staz."
VENTO = "Velocità del vento a 2 m media scalare oraria"
VENTO_VETT = "Velocità del vento a 2 m media vettoriale oraria"
SFILATO = "Vento sfilato a 2 m orario"
DIR_SCAL, DIR_VETT = (f"Direzione del vento a 2 m media {x} nell'ora" for x in ("scalare", "vettoriale"))
DIR_PREV = "Direzione prevalente oraria a 2 m"
PAR, ELIOFANIA = "Radiazione fot. att.totale oraria", "Eliofania oraria"
BAGNATURA = "Bagnatura fogliare oraria"

# variabili misurate dallo stesso sensore: si guastano insieme
SENSORI = {
    "pluviometro": [PIOGGIA], "radiometro": [RADIAZIONE], "par": [PAR], "eliofanometro": [ELIOFANIA],
    "termoigrometro": [TMED, TMAX, TMIN, UMIDITA], "barometro": [PRESSIONE], "bagnatura": [BAGNATURA],
    "anemometro": [VENTO, VENTO_VETT, SFILATO, DIR_SCAL, DIR_VETT, DIR_PREV],
}
VARIABILI_SINTETICHE = [v for gruppo in SENSORI.values() for v in gruppo]


# ====================================================================================
# celle ERA5
# ====================================================================================
def celle_vicine(lat, lon, lat_era5, lon_era5, terra):
    """Cella di terra piu' vicina a ogni stazione. Ritorna (righe, colonne, distanza_km)."""
    ii, jj = np.where(terra)
    dy = (np.asarray(lat)[:, None] - lat_era5[ii]) * 111.2
    dx = (np.asarray(lon)[:, None] - lon_era5[jj]) * 111.2 * np.cos(np.deg2rad(np.asarray(lat)))[:, None]
    d = np.hypot(dx, dy)
    k = d.argmin(1)
    return ii[k], jj[k], d[np.arange(len(k)), k]


def _pressione_vapore(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def _leggi_celle(file, ri, co, n=None):
    """Variabili ERA5 nelle celle (T, S); n = solo le prime n ore."""
    with xr.open_dataset(file) as d:
        if n is not None:
            d = d.isel(time=slice(0, n))
        tempi = d["time"].values
        out = {v: d[v].values[:, ri, co].astype(float) for v in VAR_ERA5}
    return tempi, out


def era5_orario(dir_era5, anno, ri, co):
    """Variabili del cubo da ERA5 per un anno. Ritorna (tempi (T,), dict {variabile: (T, S)}).
    L'ultima ora dell'anno usa la prima ora del file successivo (NaN se il file manca)."""
    dir_era5 = Path(dir_era5)
    tempi, e = _leggi_celle(dir_era5 / f"{anno}.nc", ri, co)
    succ = dir_era5 / f"{anno + 1}.nc"
    atteso = tempi[-1] + np.timedelta64(1, "h")
    coda = {v: np.full((1, len(ri)), np.nan) for v in VAR_ERA5}
    if succ.exists():
        t1, c = _leggi_celle(succ, ri, co, n=1)
        if t1[0] == atteso:
            coda = c
    e = {v: np.concatenate([e[v], coda[v]]) for v in VAR_ERA5}

    media = lambda x: (x[:-1] + x[1:]) / 2
    t, td = e["t2m"] - 273.15, e["d2m"] - 273.15
    ur = np.clip(100 * _pressione_vapore(td) / _pressione_vapore(t), 0, 100)
    u, v = media(e["u10"]), media(e["v10"])
    direzione = np.rad2deg(np.arctan2(-u, -v)) % 360              # da dove soffia, gradi da nord
    pioggia, rad, ur_m = np.maximum(e["tp"][1:] * 1000, 0), np.maximum(e["ssrd"][1:] / 1000, 0), media(ur)
    bagnata = np.where((pioggia > 0.1) | (ur_m >= 90), 60.0, 0.0)
    return tempi, {
        PIOGGIA: pioggia,
        RADIAZIONE: rad,
        PAR: 0.45 * rad,
        BAGNATURA: np.where(np.isfinite(pioggia + ur_m), bagnata, np.nan),
        VENTO_VETT: np.hypot(u, v) * VENTO_10_2,
        DIR_VETT: direzione,
        DIR_SCAL: direzione,
        DIR_PREV: np.round(direzione / 45) * 45 % 360,
        TMED: media(t),
        TMAX: np.maximum(t[:-1], t[1:]),
        TMIN: np.minimum(t[:-1], t[1:]),
        UMIDITA: ur_m,
        PRESSIONE: media(e["sp"]) / 100,
        VENTO: media(np.hypot(e["u10"], e["v10"])) * VENTO_10_2,
        SFILATO: media(np.hypot(e["u10"], e["v10"])) * VENTO_10_2 * 3.6,
    }


def eliofania_stimata(rad, ra):
    """Minuti di sole nell'ora da radiazione (kJ/m2) e Ra (MJ/m2): n/N = (Rs/Ra - 0.25) / 0.5, tra 0 e 1."""
    rs = rad / 1000
    frazione = np.divide(rs, ra, out=np.zeros_like(rs), where=ra > 0.05)      # sole quasi all'orizzonte: 0
    return np.where(np.isfinite(rs), 60 * np.clip((frazione - 0.25) / 0.5, 0, 1), np.nan)


# ====================================================================================
# buchi noti
# ====================================================================================
def elenco_difetti(codici, anni, seed=0):
    """Buchi da inserire, con seed fisso (la 'verita'' con cui confrontare quality.py).
    Ritorna DataFrame: cod_st, variabile ('tutte' o nome), inizio, fine (esclusa), tipo:
      breve    1-6 ore di una variabile
      sensore  5-60 giorni di tutte le variabili di un sensore (SENSORI), una riga per variabile
      comune   1-20 giorni di tutte le variabili
      notte    solo le ore 18-06 UTC di radiazione, PAR o eliofania, per 10-40 giorni
      assente  sensore mai presente, una riga per variabile
      dismessa tutte le variabili fino alla fine della serie
    I buchi possono sovrapporsi."""
    rng = np.random.default_rng(seed)
    t0, t1 = pd.Timestamp(min(anni), 1, 1), pd.Timestamp(max(anni) + 1, 1, 1)
    ore_tot = int((t1 - t0) / pd.Timedelta(hours=1))
    righe = []

    def aggiungi(cod, var, tipo, ore):
        a = t0 + pd.Timedelta(hours=int(rng.integers(0, ore_tot)))
        for v in np.atleast_1d(var):
            righe.append((int(cod), str(v), a, min(a + pd.Timedelta(hours=int(ore)), t1), tipo))

    for cod in codici:
        for _ in range(len(anni)):
            for _ in range(8):
                aggiungi(cod, rng.choice(VARIABILI_SINTETICHE), "breve", rng.integers(1, 7))
            aggiungi(cod, SENSORI[rng.choice(list(SENSORI))], "sensore", 24 * rng.integers(5, 61))
            aggiungi(cod, "tutte", "comune", 24 * rng.integers(1, 21))
            aggiungi(cod, rng.choice(VARIABILI_LUCE), "notte", 24 * rng.integers(10, 41))
    scelti = rng.permutation(np.asarray(codici))
    n = max(1, len(scelti) // 12)
    for cod in scelti[:n]:
        a = t0 + pd.Timedelta(hours=int(ore_tot * rng.uniform(0.4, 0.8)))
        righe.append((int(cod), "tutte", a, t1, "dismessa"))
    for cod in scelti[n:2 * n]:
        for v in SENSORI[rng.choice(["barometro", "anemometro", "radiometro", "eliofanometro", "bagnatura"])]:
            righe.append((int(cod), v, t0, t1, "assente"))
    return pd.DataFrame(righe, columns=["cod_st", "variabile", "inizio", "fine", "tipo"])


def applica_difetti(cubo, difetti):
    """Scrive NaN nel cubo (sul posto) per ogni riga di elenco_difetti."""
    ore = pd.DatetimeIndex(cubo.tempi).hour.values
    for r in difetti.itertuples():
        a, b = np.searchsorted(cubo.tempi, [np.datetime64(r.inizio), np.datetime64(r.fine)])
        if a == b:
            continue
        j = cubo.indice_stazione(r.cod_st)[0]
        for nome in (VARIABILI_SINTETICHE if r.variabile == "tutte" else [r.variabile]):
            x = cubo.dati[a:b, cubo.indice_variabile(nome), j]       # vista
            x[((ore[a:b] >= 18) | (ore[a:b] < 6)) if r.tipo == "notte" else slice(None)] = np.nan


# ====================================================================================
# scrittura
# ====================================================================================
def _controlla_uscita(dir_out):
    """Errore se in dir_out ci sono cubi non sintetici: i nomi dei file sono gli stessi, non vanno sovrascritti."""
    for f in dir_out.glob("meteo_*.nc"):
        with xr.open_dataset(f) as d:
            if d.attrs.get("origine") != ORIGINE:
                raise ValueError(f"{f} non e' un cubo sintetico: scegli un'altra cartella")


def crea_cubo_sintetico(cubo, dir_era5, dir_out=None, anni=None, difetti=True, seed=0):
    """Scrive i meteo_<anno>.nc sintetici con gli stessi codici stazione e anni di `cubo`.

    cubo    : Cubo da cui prendere codici, posizioni e anni (nient'altro)
    dir_era5: cartella con <anno>.nc di ERA5-Land orario
    dir_out : default data/sintetico/cubi (accanto alla cartella dei dati esterni)
    difetti : False = serie complete
    Stazioni nella stessa cella: piccole differenze costanti, per non avere serie identiche.
    Scrive anche difetti.csv (buchi inseriti) nella cartella superiore. Ritorna la lista dei file."""
    dir_out = Path(dir_out) if dir_out else leggi_percorsi()["esterni"].parent / "sintetico" / "cubi"
    dir_out = dir_out.expanduser().resolve()
    dir_era5 = Path(dir_era5).expanduser()
    _controlla_uscita(dir_out)

    if anni is None:
        anni = sorted(int(a) for a in cubo.attributi.get("anni") or np.unique(pd.DatetimeIndex(cubo.tempi).year))
    senza = [a for a in anni if not (dir_era5 / f"{a}.nc").exists()]
    anni = [a for a in anni if a not in senza]
    if senza:
        print(f"anni senza file ERA5, saltati: {senza}")
    if not anni:
        raise FileNotFoundError(f"Nessun file ERA5 per gli anni richiesti in {dir_era5}")

    ok = np.isfinite(cubo.meta["lat"]) & np.isfinite(cubo.meta["lon"])
    if not ok.all():
        print(f"{(~ok).sum()} stazioni senza coordinate, escluse")
    codici = np.asarray(cubo.cod_stazione)[ok].astype(int)

    with xr.open_dataset(dir_era5 / f"{anni[0]}.nc") as d:
        la, lo = d["latitude"].values, d["longitude"].values
        terra = np.isfinite(d["t2m"].isel(time=0).values)
        sp = d["sp"].mean("time").values / 100
    ri, co, dist = celle_vicine(cubo.meta["lat"][ok], cubo.meta["lon"][ok], la, lo, terra)
    quota = np.maximum(44331 * (1 - (sp[ri, co] / 1013.25) ** (1 / 5.256)), 0)     # atmosfera standard
    ripetute = pd.Series(list(zip(ri, co))).duplicated().to_numpy()
    print(f"{len(codici)} stazioni in {len(codici) - ripetute.sum()} celle; "
          f"distanza massima dalla cella {dist.max():.0f} km")

    rng = np.random.default_rng(seed)
    dt_st = np.where(ripetute, rng.normal(0, 0.3, len(codici)), 0)
    f_pioggia, f_vento = (np.where(ripetute, rng.lognormal(0, 0.05, len(codici)), 1) for _ in range(2))
    fatt = {PIOGGIA: f_pioggia, VENTO: f_vento, VENTO_VETT: f_vento, SFILATO: f_vento}

    tab = elenco_difetti(codici, anni, seed) if difetti else None
    dir_out.mkdir(parents=True, exist_ok=True)
    if tab is not None:
        tab.to_csv(dir_out.parent / "difetti.csv", index=False)

    meta = {"lat": la[ri], "lon": lo[co], "alt": quota}
    file = []
    for anno in anni:
        tempi, valori = era5_orario(dir_era5, anno, ri, co)
        dati = np.full((len(tempi), len(VARIABILI_CUBO), len(codici)), np.nan, dtype=np.float32)
        c = Cubo(dati, tempi, VARIABILI_CUBO, codici, meta=meta)
        for nome, x in valori.items():
            if nome in (TMED, TMAX, TMIN):
                x = x + dt_st
            dati[:, c.indice_variabile(nome), :] = x * fatt.get(nome, 1)
        ra = eto_fao56_oraria(c)[1]
        dati[:, c.indice_variabile(ELIOFANIA), :] = eliofania_stimata(valori[RADIAZIONE], ra)
        if tab is not None:
            applica_difetti(c, tab)
        riempi_notte_con_zero(c)                # stesso ordine di importa_anno
        dati[:, c.indice_variabile("ETo FAO56"), :] = eto_fao56_oraria(c)[0]

        ds = xr.Dataset(
            {"value": (("time", "variable", "station"), dati)},
            coords={"time": tempi, "variable": VARIABILI_CUBO, "station": codici,
                    "lat": ("station", meta["lat"]), "lon": ("station", meta["lon"]),
                    "alt": ("station", quota), "province": ("station", np.full(len(codici), ""))},
            attrs={"year": int(anno), "stamp": "start", "notte": "zero", "origine": ORIGINE,
                   "created": dt.datetime.now().isoformat(timespec="seconds")})
        f = dir_out / f"meteo_{anno}.nc"
        ds.to_netcdf(f, encoding={"value": {"zlib": True}})
        print(f"{anno}: scritto", flush=True)
        file.append(f)
    return file
