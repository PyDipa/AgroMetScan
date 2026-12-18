# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Aggregazione temporale dal cubo orario.

Regole:
- l'assegnazione al giorno/mese usa Cubo.tempi, che e' l'INIZIO dell'intervallo
  orario: la pioggia 23-24 del giorno X (timestamp 23:00) resta nel giorno X;
- accumulo sempre in float64 (lo storage resta float32);
- un periodo è valido solo se la frazione di ore valide >= frac_min, rispetto
  alle ore ATTESE del calendario (un mese a metà dei dati finisce a NaN);
- per i cumulati ('somma') NON si riscala per le ore mancanti: la soglia decide
  l'ammissibilità, il valore è la somma delle ore valide;
- COPERTURA GIORNALIERA (copertura=True): un giorno e' usato solo se ha dati ben distribuiti:
  medie/max/min -> almeno 1 ora valida in ognuna delle 4 fasce da 6 ore (0-5, 6-11, 12-17, 18-23);
  cumulati ('somma') -> almeno 20 ore valide. I giorni scartati diventano NaN prima di aggregare;
- i periodi ai bordi senza nessuna stazione valida vengono tolti (es. l'ora che cade
  in dicembre dell'anno prima del primo anno caricato).
"""
import numpy as np
from ..catalog import leggi_specifica

ORE_MIN_CUMULATO = 20   # ore valide minime in un giorno per i cumulati
_UNITA = {"D": "datetime64[D]", "M": "datetime64[M]"}


def _ore_attese(periodi, frequenza):
    """calcola il numero di ore attese in ciascun priodo contenuto in "priodi"
     sapendo che il periodo (singola riga di periodi) è un timestamp a frequenza D o M
     o altro specificato in"frequenza" """
    if frequenza == "D":
        return np.full(len(periodi), 24.0)
    succ = (periodi + np.timedelta64(1, "M")).astype("datetime64[D]")
    return (succ - periodi.astype("datetime64[D]")).astype(float) * 24.0


def copertura_giornaliera(x, tempi):
    """Copertura oraria di ogni giorno. x (T,S), tempi orari regolari.
    Ritorna (giorni, n_ore, fasce_ok): giorni (D,), n_ore (D,S) ore valide nel giorno,
    fasce_ok (D,S) True se ognuna delle 4 fasce da 6 ore ha almeno un dato."""
    h0 = int(tempi[0].astype("datetime64[h]").astype(int) % 24)   # ora del primo timestamp
    tot = -(-(h0 + len(x)) // 24) * 24                            # completo i giorni con NaN
    ok = np.zeros((tot, x.shape[1]), bool)
    ok[h0:h0 + len(x)] = np.isfinite(x)
    ok = ok.reshape(-1, 4, 6, x.shape[1])                         # (giorni, fasce, ore, stazioni)
    giorni = tempi[0].astype("datetime64[D]") + np.arange(tot // 24)
    return giorni, ok.sum(axis=(1, 2)), ok.any(axis=2).all(axis=1)


def giorno_valido(n_ore, fasce_ok, aggregazione):
    """Regola di copertura: cumulati >= 20 ore; medie/max/min una fascia da 6 ore per volta."""
    return n_ore >= ORE_MIN_CUMULATO if aggregazione == "somma" else fasce_ok


def aggrega(cubo, variabile, frequenza="M", frac_min=0.8, stazioni=None, copertura=True):
    """Aggrega una variabile a scala giornaliera ('D') o mensile ('M').

    Ritorna (periodi, valori, frac_valida):
      periodi    : datetime64[D|M] (P,)
      valori     : float64 (P, S) con NaN dove la completezza è insufficiente
      frac_valida: float64 (P, S) frazione di ore valide (utile per il QC)
    """
    if frequenza not in _UNITA:
        raise ValueError("frequenza supportate: 'D', 'M'")
    spec = leggi_specifica(variabile)
    x = cubo.dati[:, cubo.indice_variabile(variabile), :][:, cubo.indice_stazione(stazioni)].astype(np.float64)
    if copertura:   # scarto (NaN) i giorni con dati mal distribuiti
        giorni, n_ore, fasce_ok = copertura_giornaliera(x, cubo.tempi)
        ok_g = giorno_valido(n_ore, fasce_ok, spec.aggregazione)
        x = np.where(ok_g[(cubo.tempi.astype("datetime64[D]") - giorni[0]).astype(int)], x, np.nan)
    # per ogni timestamp orario scrive anno-mese di appartenenza
    chiavi = cubo.tempi.astype(_UNITA[frequenza])
    periodi, inizio = np.unique(chiavi, return_index=True)      # tempi ordinati: ogni periodo e' un blocco di righe
    fine = np.append(inizio[1:], len(x))
    attese = _ore_attese(periodi, frequenza)

    S = x.shape[1]
    valori = np.full((len(periodi), S), np.nan)
    frac = np.zeros((len(periodi), S))
    for p in range(len(periodi)):
        blk = x[inizio[p]:fine[p]]
        ok = np.isfinite(blk)
        n = ok.sum(axis=0)
        frac[p] = n / attese[p]
        with np.errstate(all="ignore"):
            if spec.aggregazione == "somma":
                v = np.where(ok, blk, 0.0).sum(axis=0)
            elif spec.aggregazione == "media":
                v = np.where(ok, blk, 0.0).sum(axis=0) / n
            elif spec.aggregazione == "max":
                v = np.nanmax(np.where(ok, blk, -np.inf), axis=0)
            else:
                v = np.nanmin(np.where(ok, blk, np.inf), axis=0)
        v = np.where(frac[p] >= frac_min, v, np.nan)
        valori[p] = v

    # tolgo i periodi ai BORDI senza nessuna stazione valida: con timestamp a inizio ora
    # la prima ora del file Arsial (stampata 00:00 del 1 gen) cade nel mese di dicembre prima
    valido = (frac >= frac_min).any(axis=1)
    if valido.any():
        i0 = valido.argmax()
        i1 = len(valido) - valido[::-1].argmax()
        periodi, valori, frac = periodi[i0:i1], valori[i0:i1], frac[i0:i1]

    # check silenzioso: su N anni caricati devo avere 12*N mesi (o 365/366 giorni per anno)
    if "anni" in cubo.attributi:
        a0, a1 = min(cubo.attributi["anni"]), max(cubo.attributi["anni"])
        if frequenza == "M":
            attesi = 12 * (a1 - a0 + 1)
        else:
            attesi = int((np.datetime64(f"{a1 + 1}-01-01") - np.datetime64(f"{a0}-01-01")).astype(int))
        if len(periodi) != attesi:
            import warnings
            warnings.warn(f"aggrega: per gli anni {a0}-{a1} attesi {attesi} periodi "
                          f"(frequenza {frequenza}), trovati {len(periodi)}: dati mancanti ai bordi "
                          "o ultimo anno incompleto?")
    return periodi, valori, frac


def mensile_per_anno(cubo, variabile, frac_min=0.8, stazioni=None):
    """Valori mensili organizzati (anno, mese, stazione).

    Ritorna (anni, valori) con valori shape (Y, 12, S); NaN dove manca il dato.
    """
    mesi, vals, _ = aggrega(cubo, variabile, "M", frac_min, stazioni)
    anni_mesi = mesi.astype("datetime64[Y]").astype(int) + 1970
    mese = mesi.astype(int) % 12  # 0..11
    anni = np.arange(anni_mesi.min(), anni_mesi.max() + 1)
    out = np.full((len(anni), 12, vals.shape[1]), np.nan)
    out[anni_mesi - anni[0], mese, :] = vals
    return anni, out
