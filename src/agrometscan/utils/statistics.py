# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Statistiche sui cubi (profili mensili con pooling)."""
import numpy as np

from .aggregation import mensile_per_anno


def statistiche_profilo_mensile(cubo, variabile, stazioni=None, frac_min=0.8, n_min=5):
    """Statistiche per mese con POOLING di anni x stazioni.

    Ritorna dict con 'p10','p25','p50','p75','p90','n' (12,) ; i percentili sono
    NaN dove i dati poolati sono meno di n_min.
    """
    _, v = mensile_per_anno(cubo, variabile, frac_min, stazioni)   # (Y, 12, S)
    pooled = v.transpose(1, 0, 2).reshape(12, -1)                  # (12, Y*S)
    n = np.isfinite(pooled).sum(axis=1)
    out = {"n": n}
    qs = {"p10": 10, "p25": 25, "p50": 50, "p75": 75, "p90": 90}
    for k, q in qs.items():
        with np.errstate(all="ignore"):
            r = np.nanpercentile(pooled, q, axis=1) if pooled.size else np.full(12, np.nan)
        out[k] = np.where(n >= n_min, r, np.nan)
    return out
