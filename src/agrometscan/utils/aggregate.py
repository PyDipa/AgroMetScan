"""Aggregazione temporale dal cubo orario.

Regole:
- l'assegnazione al giorno/mese usa l'INIZIO dell'intervallo orario
  (Cube.period_times), quindi con timestamp a fine ora la pioggia 23-24 del
  giorno X resta nel giorno X;
- accumulo sempre in float64 (lo storage resta float32);
- un periodo è valido solo se la frazione di ore valide >= min_frac, rispetto
  alle ore ATTESE del calendario (un mese a metà dei dati finisce a NaN);
- per i cumulati ('sum') NON si riscala per le ore mancanti: la soglia decide
  l'ammissibilità, il valore è la somma delle ore valide.
"""
import numpy as np
from ..catalog import get_spec

_UNIT = {"D": "datetime64[D]", "M": "datetime64[M]"}


def _expected_hours(periods, freq):
    if freq == "D":
        return np.full(len(periods), 24.0)
    nxt = (periods + 1).astype("datetime64[D]")
    return (nxt - periods.astype("datetime64[D]")).astype(float) * 24.0


def aggregate(cube, var, freq="M", min_frac=0.8, stations=None):
    """Aggrega una variabile a scala giornaliera ('D') o mensile ('M').

    Ritorna (periods, values, valid_frac):
      periods    : datetime64[D|M] (P,)
      values     : float64 (P, S) con NaN dove la completezza è insufficiente
      valid_frac : float64 (P, S) frazione di ore valide (utile per il QC)
    """
    if freq not in _UNIT:
        raise ValueError("freq supportate: 'D', 'M'")
    spec = get_spec(var)
    x = cube.data[:, cube.var_index(var), :][:, cube.station_index(stations)].astype(np.float64)

    keys = cube.period_times.astype(_UNIT[freq])
    periods, inv = np.unique(keys, return_inverse=True)
    exp = _expected_hours(periods, freq)

    S = x.shape[1]
    values = np.full((len(periods), S), np.nan)
    frac = np.zeros((len(periods), S))
    for p in range(len(periods)):
        blk = x[inv == p]
        ok = np.isfinite(blk)
        n = ok.sum(axis=0)
        frac[p] = n / exp[p]
        with np.errstate(all="ignore"):
            if spec.agg == "sum":
                v = np.where(ok, blk, 0.0).sum(axis=0)
            elif spec.agg == "mean":
                v = np.where(ok, blk, 0.0).sum(axis=0) / n
            elif spec.agg == "max":
                v = np.nanmax(np.where(ok, blk, -np.inf), axis=0)
            else:
                v = np.nanmin(np.where(ok, blk, np.inf), axis=0)
        v = np.where(frac[p] >= min_frac, v, np.nan)
        values[p] = v
    return periods, values, frac


def monthly_by_year(cube, var, min_frac=0.8, stations=None):
    """Valori mensili organizzati (anno, mese, stazione).

    Ritorna (years, values) con values shape (Y, 12, S); NaN dove manca il dato.
    """
    months, vals, _ = aggregate(cube, var, "M", min_frac, stations)
    yrs = months.astype("datetime64[Y]").astype(int) + 1970
    mon = months.astype(int) % 12  # 0..11
    years = np.arange(yrs.min(), yrs.max() + 1)
    out = np.full((len(years), 12, vals.shape[1]), np.nan)
    out[yrs - years[0], mon, :] = vals
    return years, out
