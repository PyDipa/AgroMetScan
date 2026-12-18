# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fire Weather Index (FWI), sistema canadese usato anche da EFFIS.

Equazioni di Van Wagner e Pickett (1985), Forestry Technical Report 33: i numeri tra parentesi sono quelli del rapporto.
Per la verifica: il rapporto contiene 49 giorni di esempio.

    ingressi (giorni, stazioni), a mezzogiorno solare: temperatura (gradi C), umidita' (%), vento a 10 m (km/h),
    pioggia delle 24 ore precedenti (mm)

L'indice ha memoria: ogni giorno parte dai codici di umidita' del giorno prima (FFMC, DMC, DC).
L'FWI non va mediato nel tempo o nello spazio: per le medie c'e' il DSR, oppure si contano i giorni sopra una soglia.
"""
import numpy as np

INIZIO = (85.0, 6.0, 15.0)                                                   # FFMC, DMC, DC di partenza
DURATA_DMC = np.array([6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0])            # tabella 1
DURATA_DC = np.array([-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6])             # tabella 2
# classi di pericolo EFFIS (limite inferiore compreso)
CLASSI = (("basso", 0.0), ("moderato", 11.2), ("alto", 21.3), ("molto alto", 38.0), ("estremo", 50.0), ("molto estremo", 70.0))


def ffmc(f, t, h, w, r):
    """Umidita' dei combustibili fini (strato superficiale, memoria di circa 1 giorno)."""
    m = 147.2 * (101 - f) / (59.5 + f)                                                              # (1)
    rf = np.maximum(r - 0.5, 1e-9)                                                                  # (2)
    mr = m + 42.5 * rf * np.exp(-100 / (251 - m)) * (1 - np.exp(-6.93 / rf))                        # (3a)
    mr = mr + np.where(m > 150, 0.0015 * (m - 150) ** 2 * np.sqrt(rf), 0)                           # (3b)
    m = np.where(r > 0.5, np.minimum(mr, 250), m)
    comune = 0.18 * (21.1 - t) * (1 - np.exp(-0.115 * h))
    ed = 0.942 * h ** 0.679 + 11 * np.exp((h - 100) / 10) + comune                                  # (4)
    ew = 0.618 * h ** 0.753 + 10 * np.exp((h - 100) / 10) + comune                                  # (5)
    k = lambda x: (0.424 * (1 - x ** 1.7) + 0.0694 * np.sqrt(w) * (1 - x ** 8)) * 0.581 * np.exp(0.0365 * t)   # (6, 7)
    asciuga = ed + (m - ed) * 10 ** -k(h / 100)                                                     # (8)
    bagna = ew - (ew - m) * 10 ** -k((100 - h) / 100)                                               # (9)
    m = np.where(m > ed, asciuga, np.where(m < ew, bagna, m))
    return np.clip(59.5 * (250 - m) / (147.2 + m), 0, 101)                                          # (10)


def dmc(p, t, h, r, mese):
    """Umidita' dello strato organico poco profondo (memoria di circa 12 giorni)."""
    re = 0.92 * r - 1.27                                                                            # (11)
    m0 = 20 + 280 * np.exp(-0.023 * p)                                # (12), con le costanti del programma ufficiale F-32
    ln_p = np.log(np.maximum(p, 1e-9))
    b = np.where(p <= 33, 100 / (0.5 + 0.3 * p), np.where(p <= 65, 14 - 1.3 * ln_p, 6.2 * ln_p - 17.2))   # (13)
    mr = m0 + 1000 * re / (48.77 + b * re)                                                          # (14)
    pr = np.maximum(244.72 - 43.43 * np.log(np.maximum(mr - 20, 1e-9)), 0)                          # (15)
    k = 1.894 * (np.maximum(t, -1.1) + 1.1) * (100 - h) * DURATA_DMC[mese - 1] * 1e-6               # (16)
    return np.where(r > 1.5, pr, p) + 100 * k                                                       # (17)


def dc(d, t, r, mese):
    """Siccita' degli strati profondi (memoria di circa 50 giorni)."""
    rd = 0.83 * r - 1.27                                                                            # (18)
    q = 800 * np.exp(-d / 400)                                                                      # (19)
    dr = np.maximum(400 * np.log(800 / np.maximum(q + 3.937 * rd, 1e-9)), 0)                        # (20, 21)
    v = np.maximum(0.36 * (np.maximum(t, -2.8) + 2.8) + DURATA_DC[mese - 1], 0)                     # (22)
    return np.where(r > 2.8, dr, d) + 0.5 * v                                                       # (23)


def indici(f, p, d, w):
    """Dai tre codici e dal vento: ISI (propagazione), BUI (combustibile disponibile), FWI, DSR."""
    m = 147.2 * (101 - f) / (59.5 + f)
    isi = 0.208 * np.exp(0.05039 * w) * 91.9 * np.exp(-0.1386 * m) * (1 + m ** 5.31 / 4.93e7)       # (24-26)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(p + d > 0, 0.8 * p * d / (p + 0.4 * d), 0)                                     # (27a)
        bui = np.where(p <= 0.4 * d, x, p - (1 - 0.8 * d / (p + 0.4 * d)) * (0.92 + (0.0114 * p) ** 1.7))    # (27b)
    bui = np.maximum(np.where(p + d > 0, bui, 0), 0)
    fd = np.where(bui <= 80, 0.626 * bui ** 0.809 + 2, 1000 / (25 + 108.64 * np.exp(-0.023 * bui)))          # (28)
    b = 0.1 * isi * fd                                                                              # (29)
    fwi = np.where(b > 1, np.exp(2.72 * (0.434 * np.log(np.maximum(b, 1))) ** 0.647), b)            # (30)
    return isi, bui, fwi, 0.0272 * fwi ** 1.77                                                      # (31)


def calcola_fwi(t, h, w, r, giorni, fermi=3, avvio=60):
    """FWI giornaliero. t, h, w, r: (G, S) ; giorni: datetime64[D] consecutivi.
    Dove manca un ingresso il risultato e' NaN e:
      - buco fino a `fermi` giorni: i codici restano fermi e si riprende da li'
      - buco piu' lungo: si riparte dai valori iniziali e i primi `avvio` giorni si scartano (l'indice ha memoria);
        lo stesso all'inizio della serie
    Ritorna dict ffmc, dmc, dc, isi, bui, fwi, dsr, tutti (G, S)."""
    mesi = giorni.astype("datetime64[M]").astype(int) % 12 + 1
    G, S = t.shape
    ok = np.isfinite(t + h + w + r)
    h, w, r = np.clip(h, 0, 100), np.maximum(w, 0), np.maximum(r, 0)
    out = {k: np.full((G, S), np.nan) for k in ("ffmc", "dmc", "dc", "isi", "bui", "fwi", "dsr")}
    f, p, d = (np.full(S, x) for x in INIZIO)
    buco, dopo = np.full(S, fermi + 1), np.zeros(S, int)                     # giorni mancanti di fila; giorni validi dall'avvio
    for g in range(G):
        j = np.flatnonzero(ok[g])
        riparte = j[buco[j] > fermi]
        f[riparte], p[riparte], d[riparte] = INIZIO
        dopo[riparte] = 0
        buco[~ok[g]] += 1
        buco[j] = 0
        dopo[j] += 1
        f[j] = ffmc(f[j], t[g, j], h[g, j], w[g, j], r[g, j])
        p[j] = dmc(p[j], t[g, j], h[g, j], r[g, j], mesi[g])
        d[j] = dc(d[j], t[g, j], r[g, j], mesi[g])
        b = j[dopo[j] > avvio]
        for k, x in zip(("isi", "bui", "fwi", "dsr"), indici(f[b], p[b], d[b], w[g, b])):
            out[k][g, b] = x
        out["ffmc"][g, b], out["dmc"][g, b], out["dc"][g, b] = f[b], p[b], d[b]
    return out
