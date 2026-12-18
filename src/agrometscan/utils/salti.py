# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Salti nel tempo e tendenze, dalla differenza mensile tra un dataset di riferimento e le stazioni.

Idea: se la differenza cambia di colpo con TUTTI i dataset insieme, e' piu' probabile che sia cambiata la stazione (sensore,
posizione, dintorni) che non tutti i dataset. I dataset pero' non sono del tutto indipendenti tra loro: un salto e' un
sospetto da controllare nei registri della stazione, non una prova.
"""
import numpy as np
import pandas as pd
from scipy import stats

MESI_LATO = 24          # mesi validi che servono prima e dopo il salto
SOGLIA = 13.0           # test SNHT: superata per caso da circa 1 serie omogenea su 100 (simulazione, 60-312 mesi)


def togli_mese(x, mese):
    """x (M, S) meno la media di ogni mese dell'anno, per stazione."""
    tab = pd.DataFrame(x)
    return (tab - tab.groupby(mese).transform("mean")).to_numpy()


def cerca_salto(d, lato=MESI_LATO):
    """Salto piu' evidente in una serie (M,) con NaN, test SNHT (Alexandersson 1986) corretto per l'autocorrelazione.
    Ritorna (t, posizione del primo mese dopo il salto); (nan, -1) se la serie e' troppo corta."""
    i = np.flatnonzero(np.isfinite(d))
    n = len(i)
    if n < 2 * lato or np.std(d[i]) == 0:
        return np.nan, -1
    z = (d[i] - d[i].mean()) / d[i].std(ddof=1)
    k = np.arange(lato, n - lato + 1)                                        # mesi prima del salto
    somma = np.cumsum(z)
    t = somma[k - 1] ** 2 / k + (somma[-1] - somma[k - 1]) ** 2 / (n - k)
    m = k[t.argmax()]
    resto = np.concatenate([z[:m] - z[:m].mean(), z[m:] - z[m:].mean()])     # senza il salto: quanto un mese somiglia al prima
    rho = np.clip((resto[1:] * resto[:-1]).sum() / (resto ** 2).sum(), 0, 0.95)
    return t.max() * (1 - rho) / (1 + rho), i[m]


def salti_stazioni(differenze, codici, mesi):
    """differenze: {dataset: (M, S)}, dataset - stazione senza il ciclo annuale. Cerca il salto nella media dei dataset (solo
    i mesi che hanno tutti) e lo misura su ognuno. concorde = stesso segno con tutti e almeno meta' del salto medio.
    Ritorna DataFrame: cod_st, mese, t, concorde, sospetto, salto_<dataset>. Il salto e' dataset - stazione: positivo =
    dopo, la stazione misura di meno."""
    righe = []
    insieme = np.mean(list(differenze.values()), axis=0)
    for s in range(len(codici)):
        t, p = cerca_salto(insieme[:, s])
        if p < 0:
            continue
        ok = np.isfinite(insieme[:, s])
        prima, dopo = ok & (np.arange(len(mesi)) < p), ok & (np.arange(len(mesi)) >= p)
        salto = {d: x[dopo, s].mean() - x[prima, s].mean() for d, x in differenze.items()}
        medio = np.mean(list(salto.values()))
        concorde = all(x * np.sign(medio) >= abs(medio) / 2 for x in salto.values())
        righe.append({"cod_st": codici[s], "mese": str(mesi[p]), "t": t, "concorde": concorde, "sospetto": concorde and t > SOGLIA}
                     | {f"salto_{d}": x for d, x in salto.items()})
    return pd.DataFrame(righe)


def annuale(x, anno, mesi_min=10):
    """Media per anno di x (M, S), NaN con meno di mesi_min mesi. Ritorna DataFrame anno x stazione."""
    g = pd.DataFrame(x).groupby(anno)
    return g.mean().where(g.count() >= mesi_min)


def pendenza(anni, y):
    """Pendenza di Theil-Sen per decennio: mediana delle pendenze tra tutte le coppie di anni. y (A,) con NaN."""
    ok = np.isfinite(y)
    a, b = np.asarray(anni)[ok], y[ok]
    i, j = np.triu_indices(len(a), 1)
    return 10 * np.median((b[j] - b[i]) / (a[j] - a[i]))


def margine(anni, y):
    """Incertezza al 95% (±, per decennio) della pendenza di Theil-Sen: errore standard della retta, allargato se gli anni vicini
    si somigliano. Se |pendenza| < margine la tendenza non si distingue da zero. y (A,) con NaN."""
    ok = np.isfinite(y)
    a, b = np.asarray(anni)[ok].astype(float), y[ok]
    n, x = len(a), a - a.mean()
    resto = b - pendenza(a, b) / 10 * x
    resto = resto - resto.mean()
    var = (resto ** 2).sum()
    rho = (resto[1:] * resto[:-1]).sum() / var if var > 0 else 0
    rho = np.clip((n * rho + 2) / (n - 4), 0, 0.9)                           # su serie corte rho viene sottostimato
    errore = np.sqrt(var / (n - 2) / (x ** 2).sum() * (1 + rho) / (1 - rho))
    return 10 * stats.t.ppf(0.975, n - 2) * errore
