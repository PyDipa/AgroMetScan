# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Percorsi, import dei grezzi Arsial e caricamento dei cubi annuali.

Flusso tipico:
    ams.imposta_percorsi(grezzi="/percorso/grezzi", dati="/percorso/cubi")  # una volta sola
    ams.setup_data()         # legge i grezzi di tutti gli anni e scrive i meteo_<anno>.nc
    cubo = ams.carica_cubo()   # legge i .nc e li unisce in un Cubo
"""
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ..catalog import VARIABILI_CUBO
from ..core import Cubo
from .hourly_index import eto_fao56_oraria, riempi_notte_con_zero

_FWF_WIDTHS = [5, 4, 12, 10, 2]
_FWF_NAMES  = ["cod_st", "var", "timestamp", "misura", "flag"]
_ENC        = "ISO-8859-1"

# config.json sta accanto a questo file

# import agrometscan.utils.data_io as dio
# _CONFIG_FILE = Path(dio._CONFIG_FILE)
# AGROMETSCAN_CONFIG (variabile d'ambiente) indica un altro config.json, es. quello dei dati sintetici
_CONFIG_FILE = Path(os.environ.get("AGROMETSCAN_CONFIG") or Path(__file__).parent / "config.json").expanduser()


# ======================================================================
# PERCORSI
# ======================================================================

def _leggi_config() -> dict:
    """Contenuto di config.json cosi' com'e': None per i percorsi mai impostati."""
    cfg = {"grezzi": None, "dati": None, "esterni": None, "analisi": None}
    if _CONFIG_FILE.exists():
        cfg.update(json.loads(_CONFIG_FILE.read_text()))
    return cfg


def leggi_percorsi() -> dict:
    """
    legge config.json ogni volta che serve
    serve in importa_anno, setup_data, carica_cubo etc
    Restituisce dizionario {'grezzi': Path|None, 'dati': Path, 'esterni': Path, 'analisi': Path}
    letti da config.json. Se 'esterni' o 'analisi' mancano, sono cartelle sorelle di 'dati'.
    Se esistono le variabili d'ambiente AGROMETSCAN_DATA e AGROMETSCAN_ANALISI, 'dati' e 'analisi' vengono da li'
    (es. nel container Docker)."""
    cfg = _leggi_config()

    # AGROMETSCAN_DATA (variabile d'ambiente, es. nel container Docker) vince su config.json
    dati = Path(os.environ.get("AGROMETSCAN_DATA") or cfg["dati"] or str(_CONFIG_FILE.parent / "data")).expanduser()
    return {
        "grezzi":  Path(cfg["grezzi"]).expanduser() if cfg["grezzi"] else None,
        "dati":    dati,
        "esterni": Path(cfg["esterni"]).expanduser() if cfg["esterni"] else dati.parent / "esterni",
        "analisi": Path(os.environ.get("AGROMETSCAN_ANALISI") or cfg["analisi"] or dati.parent / "analisi").expanduser(),
    }


def imposta_percorsi(grezzi=None, dati=None, esterni=None, analisi=None) -> dict:
    """scrive config.json e crea la cartella dei dati
    Usato una sola volta all'inizio di tutto

    grezzi  : cartella con sottocartelle per anno (es. /dati/grezzi/ con dentro 2020/, 2021/, ...)
    dati    : cartella dove scrivere i cubi .nc (viene creata se non esiste)
    esterni : cartella dei dati esterni (istat/, precipitazione/, confini/)
    analisi : cartella dei risultati (mappe, report html, tabelle)
    """
    if grezzi is None and dati is None and esterni is None and analisi is None:
        raise ValueError("Indicare almeno uno tra grezzi=, dati=, esterni=, analisi=")

    # parto dai percorsi gia' salvati per non cancellarli; quelli mai impostati restano None, cosi'
    # leggi_percorsi li ricava ogni volta da 'dati'
    cfg = _leggi_config()
    for chiave, valore in {"grezzi": grezzi, "dati": dati, "esterni": esterni, "analisi": analisi}.items():
        if valore is not None:
            cfg[chiave] = str(Path(valore).expanduser().resolve())
    # crea config.json se non esiste; riscritto ad ogni chiamata.
    _CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    percorsi = leggi_percorsi()
    percorsi["dati"].mkdir(parents=True, exist_ok=True)
    return percorsi


# ======================================================================
# LETTURA DEI GREZZI NEL FORMATO SIARL
# ======================================================================

def controlla_file(file, costante) -> Path:
    """Si ferma con un messaggio chiaro se `file` non c'e' (disco non collegato o cartella spostata).
    costante: nome della costante da correggere nello script, es. 'DIR_ERA5'. Ritorna il percorso."""
    file = Path(file).expanduser()
    if not file.exists():
        raise FileNotFoundError(
            f"dati non trovati: {file}\n"
            f"Se stanno su un disco esterno, controllare che sia collegato; altrimenti scrivere la cartella giusta in "
            f"{costante}, in testa allo script.")
    return file


def leggi_siarl(cartella) -> tuple:
    """Legge una cartella-anno nel formato di consegna ARSIAL (SIARL, Servizio Integrato Agrometeorologico
    della Regione Lazio): MASE_L1_GRAN_*.csv (grandezze), MASE_L1_SITI_*.csv (stazioni) e *.txt (misure).

    Tutto cio' che dipende dal formato sta qui. Ritorna due DataFrame:
      misure : una riga per record, solo le variabili del catalogo; colonne cod_st, timestamp (INIZIO ora, UTC),
               var_name, misura (NaN = assente), piu' var e flag originali
      siti   : indice = codice stazione; colonne lat, lon, alt, provincia
    """
    cartella = Path(cartella)

    # ==================================================================
    # LETTURA METADATA
    gran_file = sorted(cartella.glob("MASE_L1_GRAN_*.csv"))[-1]
    siti_file = sorted(cartella.glob("MASE_L1_SITI_*.csv"))[-1]
    gran = pd.read_csv(gran_file, encoding=_ENC, delimiter=";")
    siti = pd.read_csv(siti_file, encoding=_ENC, delimiter=";")

    # dizionario codice variabile (4 caratteri) - nome variabile, solo quelle del catalogo
    gran["Codice"] = gran["Codice"].astype(str).str.zfill(4)
    gran_sel = gran[gran["Descrizione grandezza"].isin(VARIABILI_CUBO)]
    var_map = dict(zip(gran_sel["Codice"], gran_sel["Descrizione grandezza"]))

    # ==================================================================
    # IMPORT DI TUTTI I FILE COI DATI DELL'ANNO
    all_df = []
    for file in sorted(cartella.glob("*.txt")):
        df = pd.read_fwf(file, widths=_FWF_WIDTHS, names=_FWF_NAMES, dtype=str)

        # in Arsial il timestamp e' la FINE dell'ora: sposto di -1 h per avere l'INIZIO
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y%m%d%H%M") - pd.Timedelta(hours=1)
        df["misura"]    = pd.to_numeric(df["misura"].str.strip().str.replace(",", ".", regex=False),
                                        errors="coerce")
        df["cod_st"]    = df["cod_st"].str.strip().astype(int)
        df["var"]       = df["var"].str.zfill(4)

        df = df[df["var"].isin(var_map.keys())]
        all_df.append(df)

    misure = pd.concat(all_df, ignore_index=True)
    misure["var_name"] = misure["var"].map(var_map)

    # ==================================================================
    # CHECK FLAG: flag 00 = ok, altrimenti (99) il dato non c'e'.
    # Qui verifico che dove il flag non e' 00 la misura sia davvero vuota.
    non_ok   = misure[misure["flag"] != "00"]
    con_dato = non_ok[non_ok["misura"].notna()]
    if con_dato.empty:
        print(f"{cartella.name}: check flag ok -> {len(non_ok)} record con flag 99, tutti senza dato")
    else:
        print(f"{cartella.name}: ATTENZIONE {len(con_dato)} record con flag 99 MA con dato. Per stazione:")
        print(con_dato.groupby("cod_st").size().to_string())

    # ==================================================================
    # metadati delle stazioni
    def _num(x):  # '13,21003' -> 13.21003
        return pd.to_numeric(x.astype(str).str.replace(",", ".", regex=False), errors="coerce")

    m = siti.drop_duplicates("Cod.Stazione").set_index("Cod.Stazione")
    siti = pd.DataFrame({"lat": _num(m["Latitudine SD"]), "lon": _num(m["Longitudine SD"]),
                         "alt": _num(m["Altitudine"]), "provincia": m["Provincia"]})
    return misure, siti


# ======================================================================
# IMPORT DI UN ANNO DAI GREZZI
# ======================================================================

def importa_anno(anno, dir_grezzi=None, dir_dati=None) -> Path:
    """Legge i grezzi di un anno (leggi_siarl) e scrive dir_dati/meteo_<anno>.nc.

    Sovrascrive sempre il .nc se gia' esiste.

    dir_grezzi : cartella radice dei grezzi (default da leggi_percorsi)
    dir_dati   : cartella dove scrivere il .nc (default da leggi_percorsi)
    """
    percorsi   = leggi_percorsi()
    dir_grezzi = Path(dir_grezzi) if dir_grezzi is not None else percorsi["grezzi"]
    dir_dati   = Path(dir_dati)   if dir_dati   is not None else percorsi["dati"]

    if dir_grezzi is None:
        raise ValueError("Percorso grezzi non impostato: usa imposta_percorsi(grezzi=...)")
    path = dir_grezzi / str(anno)
    if not path.is_dir():
        raise FileNotFoundError(f"Cartella grezzi non trovata: {path}")
    dir_dati.mkdir(parents=True, exist_ok=True)

    master, siti = leggi_siarl(path)

    # ==================================================================
    # assi del cubo: tempo orario regolare, stazioni trovate, variabili del catalogo
    tempi     = pd.date_range(master["timestamp"].min(), master["timestamp"].max(), freq="h")
    stazioni  = np.sort(master["cod_st"].unique())
    variabili = VARIABILI_CUBO

    # pre-allocazione del CUBO
    cubo = np.full((len(tempi), len(variabili), len(stazioni)), np.nan, dtype=np.float32)

    # traslo tempi, stazione id e variabili su indici incrementali da 0
    time_idx    = {t: i for i, t in enumerate(tempi)}
    station_idx = {s: i for i, s in enumerate(stazioni)}
    var_idx     = {v: i for i, v in enumerate(variabili)}

    t = master["timestamp"].map(time_idx).to_numpy()
    v = master["var_name"].map(var_idx).to_numpy()
    s = master["cod_st"].map(station_idx).to_numpy()

    cubo[t, v, s] = master["misura"].to_numpy()

    # ==================================================================
    # metadati stazioni allineati all'asse stazioni del cubo
    m = siti.reindex(stazioni)
    lat, lon, alt = (m[c].to_numpy() for c in ("lat", "lon", "alt"))
    prov = m["provincia"].fillna("").astype(str).to_numpy()

    # ==================================================================
    # zeri notturni di radiazione ed eliofania (fisica, non stima) PRIMA dell'ETo, che li usa
    cubo_tmp = Cubo(cubo, tempi, variabili, stazioni, meta={"lat": lat, "lon": lon, "alt": alt})
    n_zeri = riempi_notte_con_zero(cubo_tmp)          # scrive nel cubo (stessa memoria)
    print(f"{anno}: {n_zeri} ore notturne riempite con 0 (radiazione, eliofania)")

    # ETo FAO56 oraria: variabile derivata, calcolata sul cubo appena riempito
    cubo[:, var_idx["ETo FAO56"], :] = eto_fao56_oraria(cubo_tmp)[0]

    # ==================================================================
    # scrittura del NetCDF (nomi interni del file: time, variable, station, value)
    ds = xr.Dataset(
        {"value": (("time", "variable", "station"), cubo)},
        coords={"time": tempi, "variable": variabili, "station": stazioni,
                "lat": ("station", lat), "lon": ("station", lon),
                "alt": ("station", alt), "province": ("station", prov)},
        attrs={"year": int(anno), "stamp": "start", "notte": "zero",
               "created": dt.datetime.now().isoformat(timespec="seconds")},
    )
    finale = dir_dati / f"meteo_{anno}.nc"
    ds.to_netcdf(finale, encoding={"value": {"zlib": True}})
    return finale


# ======================================================================
# SETUP INIZIALE: importa tutti gli anni dai grezzi
# ======================================================================

def setup_data(dir_grezzi=None, dir_dati=None, anni=None, sovrascrivi=False) -> list:
    """Importa i grezzi e scrive i meteo_<anno>.nc in dir_dati.

    anni        : anni da importare (default: tutti quelli trovati in dir_grezzi).
                  Gli anni indicati esplicitamente vengono sempre rifatti: serve per
                  aggiornare l'anno in corso, es. setup_data(anni=[2026])
    sovrascrivi : False (default) salta gli anni con il .nc gia' presente;
                  True rifa' tutto da zero (es. dopo aver cambiato il codice di import)

    Restituisce la lista degli anni processati.
    """
    percorsi   = leggi_percorsi()
    dir_grezzi = Path(dir_grezzi) if dir_grezzi is not None else percorsi["grezzi"]
    dir_dati   = Path(dir_dati)   if dir_dati   is not None else percorsi["dati"]
    if dir_grezzi is None:
        raise ValueError("Percorso grezzi non impostato: usa imposta_percorsi(grezzi=...)")

    if anni is not None:
        anni, sovrascrivi = sorted(anni), True
    else:
        anni = sorted(int(d.name) for d in dir_grezzi.iterdir() if d.is_dir() and d.name.isdigit())
        if not anni:
            raise FileNotFoundError(f"Nessuna sottocartella anno trovata in {dir_grezzi}")

    fatti = []
    for anno in anni:
        if not sovrascrivi and (dir_dati / f"meteo_{anno}.nc").exists():
            print(f"{anno}: gia' presente, salto")
            continue
        print(f"{anno}...", flush=True)
        importa_anno(anno, dir_grezzi=dir_grezzi, dir_dati=dir_dati)
        fatti.append(anno)
    return fatti


# ======================================================================
# CARICAMENTO DEI CUBI GIA' PRONTI
# ======================================================================

def anni_disponibili(dir_dati=None) -> list:
    """Lista degli anni per cui esiste gia' un .nc in dir_dati."""
    dir_dati = Path(dir_dati) if dir_dati is not None else leggi_percorsi()["dati"]
    return sorted(int(f.stem.split("_")[1]) for f in dir_dati.glob("meteo_*.nc"))


def carica_cubo(anni=None, dir_dati=None, variabili=None) -> Cubo:
    """Legge i .nc gia' pronti e li unisce in un unico Cubo.

    anni     : lista di anni da caricare (default: tutti i .nc presenti)
    dir_dati : cartella dei .nc (default da leggi_percorsi)
    variabili: lista di nomi da caricare, per usare meno memoria (default: tutte). L'ordine resta quello di
               VARIABILI_CUBO; in un cubo ridotto cercare le variabili per nome (cubo.estrai), non per posizione.

    I valori si leggono un anno alla volta, direttamente nel cubo: in memoria c'e' il cubo piu' un solo anno.
    """
    dir_dati = Path(dir_dati) if dir_dati is not None else leggi_percorsi()["dati"]
    anni = sorted(anni) if anni is not None else anni_disponibili(dir_dati)

    if isinstance(variabili, str):
        variabili = [variabili]
    ignote = set(variabili or []) - set(VARIABILI_CUBO)
    if ignote:
        raise ValueError(f"Variabili non presenti nel cubo: {sorted(ignote)}")
    nomi = [v for v in VARIABILI_CUBO if variabili is None or v in variabili]
    vi = [VARIABILI_CUBO.index(v) for v in nomi]

    # primo giro: controlli, assi e metadati di ogni anno (senza i valori)
    dsets = []
    for y in anni:
        nc = dir_dati / f"meteo_{y}.nc"
        if not nc.exists():
            raise FileNotFoundError(f"Cubo mancante: {nc}\nEsegui ams.importa_anno({y}) per crearlo.")
        with xr.open_dataset(nc) as f:
            d = f.drop_vars("value").load()
        if d.attrs.get("stamp") != "start":   # .nc vecchi: timestamp a fine ora
            raise ValueError(f"{nc.name} ha timestamp a fine ora: rifallo con ams.importa_anno({y})")
        if d.attrs.get("notte") != "zero":    # .nc senza zeri notturni di radiazione/eliofania (ne' ETo notturna)
            raise ValueError(f"{nc.name} senza zeri notturni: rifallo con ams.importa_anno({y})")
        if list(d["variable"].values) != VARIABILI_CUBO:   # es. .nc senza ETo
            raise ValueError(f"{nc.name} ha un asse variabili diverso da quello attuale: "
                             f"rifallo con ams.importa_anno({y})")
        dsets.append(d)

    # assi globali: tempo orario regolare, stazioni = unione di tutti gli anni
    tempi    = pd.date_range(min(d["time"].values[0] for d in dsets),
                             max(d["time"].values[-1] for d in dsets), freq="h").values
    stazioni = np.unique(np.concatenate([d["station"].values for d in dsets]))

    # pre-allocazione e riempimento anno per anno
    shape = (len(tempi), len(nomi), len(stazioni))
    valori = np.full(shape, np.nan, dtype=np.float32)
    meta   = {k: np.full(len(stazioni), np.nan) for k in ("lat", "lon", "alt")}
    prov   = np.full(len(stazioni), "", dtype=object)

    # secondo giro: i valori, un anno alla volta
    for y, d in zip(anni, dsets):
        t0 = np.searchsorted(tempi, d["time"].values[0])    # posizione dell'anno nell'asse globale
        ti = slice(t0, t0 + len(d["time"]))
        si = np.searchsorted(stazioni, d["station"].values)  # posizione delle sue stazioni

        with xr.open_dataset(dir_dati / f"meteo_{y}.nc") as f:
            valori[ti, :, si] = f["value"].isel(variable=vi).values

        # coordinate stazioni: l'anno piu' recente vince (se ha il dato)
        for k in meta:
            x = d[k].values
            meta[k][si] = np.where(np.isfinite(x), x, meta[k][si])
        prov[si] = np.where(d["province"].values != "", d["province"].values, prov[si])

    return Cubo(valori, tempi, nomi, stazioni,
                meta=meta,
                attributi={"provincia": prov, "anni": anni})
