# SPDX-FileCopyrightText: 2025-2026 Arianna Di Paola (DroughtScan)
# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL (adattamento per AgroMetScan)
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Questo file deriva da DroughtScan (https://github.com/PyDipa/DroughtScan), GPL-3.0-or-later.
# Autori di DroughtScan: Arianna Di Paola, Leandro Rocchi, Massimiliano Pasqui.
# Avvisi originali dei file di partenza:
#   drought_scan/utils/drought_indices.py : (c) 2026 Arianna Di Paola - License: GNU General Public License v3.0 (GPLv3)
#   drought_scan/utils/statistics.py      : (c) 2025 Arianna Di Paola - License: GNU General Public License v3.0 (GPLv3)
# Modificato nel 2026 per AgroMetScan: scelta delle funzioni, nomi in italiano, calcolo su molte serie insieme.
"""Indici standardizzati (SPI, SPEI, z-score) su serie mensili o annuali.

Porting da Drought-Scan (drought_scan/utils/drought_indices.py e statistics.py):
stesso metodo, stesse formule, stesse convenzioni, cosi' i numeri coincidono.

Convenzioni (come in Drought-Scan):
- m_cal : calendario (N, 2) con colonne [mese, anno], una riga per ogni passo della serie;
- stride: scala di accumulo in mesi (SPI-2 -> stride=2: per aprile si somma marzo+aprile);
- m     : mese di riferimento (1-12);
- tb1, tb2: anni di inizio e fine della baseline (periodo di calibrazione del fit).

Metodi (prendono il nome dalla distribuzione; tra parentesi il nome in Drought-Scan):
    f_gamma    (f_spi)    : Gamma a zero inflazionato (precipitazione, portate: dati >= 0) -> SPI
    f_pearson3 (f_spei)   : Pearson III (bilanci P-ETP, dati reali anche negativi)       -> SPEI
    f_gaussian (f_zscore) : (x - media) / dev.std. della baseline                         -> z-score
Ognuno ritorna (idmesi_all, indice, coef, params) come in Drought-Scan.
In standardizza_serie il metodo si puo' dare anche per nome: 'gamma', 'pearson3', 'gaussian'.

Per molte serie insieme (province, stazioni):
    m_cal = calendario_mensile(periodi)                              # periodi datetime64[M]
    anni, spi, parametri = standardizza_serie(prec, m_cal, f_gamma, stride=2, m=4, tb1=2006, tb2=2025)

Per serie annuali (una riga per anno, es. rese): calendario_annuale(anni) e m=1, stride=1.
"""
import warnings

import numpy as np
from scipy import stats
from scipy.stats import gamma, norm, pearson3

# Taglio delle code applicato alle probabilita' cumulate prima del quantile normale:
# limita l'indice a circa +/-4 sigma (un valore mai visto in baseline satura invece di divergere).
PROB_CLIP = 3.17e-5


# ======================================================================
# CALENDARIO
# ======================================================================

def calendario_mensile(periodi) -> np.ndarray:
    """m_cal (N, 2) [mese, anno] da un vettore di date mensili (datetime64, pandas, stringhe 'AAAA-MM')."""
    p = np.asarray(periodi, dtype="datetime64[M]")
    anni = p.astype("datetime64[Y]").astype(int) + 1970
    mesi = p.astype(int) % 12 + 1
    return np.column_stack([mesi, anni])


def calendario_annuale(anni) -> np.ndarray:
    """m_cal (N, 2) per serie annuali: ogni anno e' trattato come 'mese 1' di quell'anno."""
    anni = np.asarray(anni, dtype=int)
    return np.column_stack([np.ones_like(anni), anni])


def baseline_indices(m_cal, start_baseline_year, end_baseline_year):
    """Indici (inizio, fine) in m_cal del periodo di baseline."""
    start_indices = np.where(m_cal[:, 1] == start_baseline_year)[0]
    end_indices = np.where(m_cal[:, 1] == end_baseline_year)[0]
    if len(start_indices) == 0:
        raise ValueError(f"Anno di inizio baseline {start_baseline_year} non presente in `m_cal`.")
    if len(end_indices) == 0:
        raise ValueError(f"Anno di fine baseline {end_baseline_year} non presente in `m_cal`.")
    tb1_id, tb2_id = start_indices[0], end_indices[-1]
    if tb1_id > tb2_id:
        raise ValueError("Baseline incoerente: l'inizio viene dopo la fine.")
    return tb1_id, tb2_id


_month_indices_cache = {}


def get_month_indices(month, start_year, end_year, m_cal):
    """Indici di m_cal in cui compare il mese `month` per gli anni start_year..end_year.
    Risultato in cache: chiamate ripetute con lo stesso calendario (tante serie) sono gratis."""
    key = (month, start_year, end_year, m_cal.tobytes())
    if key in _month_indices_cache:
        return _month_indices_cache[key]
    idx_list = []
    for year in range(start_year, end_year + 1):
        matches = np.where((m_cal[:, 0] == month) & (m_cal[:, 1] == year))[0]
        if matches.size == 0:
            raise ValueError(
                f"Mese {month} non trovato per l'anno {year}\n"
                f"m_cal copre {int(m_cal[:, 1].min())}-{int(m_cal[:, 1].max())}.\n"
                f"! Correggere la baseline o cercare buchi in m_cal.")
        idx_list.append(matches[0])
    idx = np.array(idx_list)
    _month_indices_cache[key] = idx
    return idx


def _get_idmesi_all_with_fallback(m, t1, t2, m_cal):
    """Indici del mese m su tutto il periodo; se il primo o l'ultimo anno sono
    incompleti riprova togliendoli."""
    for y1, y2 in [(t1, t2), (t1, t2 - 1), (t1 + 1, t2), (t1 + 1, t2 - 1)]:
        try:
            return get_month_indices(m, y1, y2, m_cal)
        except (IndexError, ValueError):
            continue
    raise ValueError(f"Impossibile trovare il mese {m} negli anni intorno a [{t1}, {t2}]: "
                     f"controllare i buchi in m_cal.")


def _resolve_indices(ts, stride, m, m_cal, tb1, tb2):
    """Valori della baseline (xbase), di tutto il periodo (x) e indici del mese m (idmesi_all),
    accumulando `stride` mesi consecutivi che finiscono nel mese m. Comune a tutti i metodi."""
    t1 = int(m_cal[0, 1])
    t2 = int(m_cal[-1, 1])
    idmesi_base = get_month_indices(m, tb1, tb2, m_cal)
    idmesi_all = _get_idmesi_all_with_fallback(m, t1, t2, m_cal)

    if stride == 1:
        xbase = ts[idmesi_base]
        x = ts[idmesi_all]
    else:
        # somma su `stride` mesi consecutivi; NaN se la finestra esce dall'inizio della serie
        a_base = np.array([idmesi_base - j for j in np.flip(np.arange(stride))]).T
        valid_base = np.all(a_base >= 0, axis=1)
        xbase = np.where(valid_base, np.sum(ts[a_base.clip(0)], axis=1), np.nan)

        a_all = np.array([idmesi_all - j for j in np.flip(np.arange(stride))]).T
        valid_all = np.all(a_all >= 0, axis=1)
        x = np.where(valid_all, np.sum(ts[a_all.clip(0)], axis=1), np.nan)
    return xbase, x, idmesi_all


def _reverse_polyfit(spi, xbase, m_cal, idmesi_all, tb1, tb2, stride, m):
    """Polinomio di 3 grado indice -> valore nativo sulla baseline (mappatura inversa
    approssimata, tenuta per compatibilita' con Drought-Scan; l'inversa esatta e' gamma_ppf_zi)."""
    years_all = m_cal[idmesi_all, 1]
    spibase = spi[(years_all >= tb1) & (years_all <= tb2)]
    if len(spibase) != len(xbase):
        warnings.warn(f"Lunghezze diverse: spibase={len(spibase)}, xbase={len(xbase)} "
                      f"(scala={stride}, mese={m}). Coefficienti inversi a NaN.", RuntimeWarning, stacklevel=2)
        return np.full(4, np.nan)
    valid = np.isfinite(spibase) & np.isfinite(xbase)
    if np.sum(valid) < 4:
        return np.full(4, np.nan)
    try:
        return np.polyfit(spibase[valid], xbase[valid], deg=3)
    except Exception as e:
        warnings.warn(f"polyfit fallito (scala={stride}, mese={m}): {e}.", RuntimeWarning, stacklevel=2)
        return np.full(4, np.nan)


# ======================================================================
# GAMMA A ZERO INFLAZIONATO (andata e ritorno esatti)
# ======================================================================

def gamma_cdf_zi(x, alpha, loc, beta, qq, shift=0.0):
    """Probabilita' cumulata Hx = qq + (1 - qq) * Gamma.cdf(x + shift).
    qq = frazione di zeri esatti nella baseline (massa in zero). NaN resta NaN."""
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    is_scalar = np.ndim(x) == 0
    Gx = gamma.cdf(x_arr + shift, a=alpha, loc=loc, scale=beta)
    Hx = qq + (1 - qq) * Gx
    Hx = np.where(x_arr <= 0, qq, Hx)          # tutto cio' che e' <= 0 sta nella massa in zero
    Hx = np.where(np.isnan(x_arr), np.nan, Hx)
    return float(Hx[0]) if is_scalar else Hx


def gamma_ppf_zi(Hx, alpha, loc, beta, qq, shift=0.0):
    """Inversa di gamma_cdf_zi: probabilita' cumulata -> valore nativo (Hx <= qq -> 0)."""
    Hx_arr = np.atleast_1d(np.asarray(Hx, dtype=float))
    is_scalar = np.ndim(Hx) == 0
    out = np.zeros(Hx_arr.shape, dtype=float)
    above = np.isfinite(Hx_arr) & (Hx_arr > qq)
    if np.any(above) and qq < 1.0:
        Gx = np.clip((Hx_arr[above] - qq) / (1 - qq), 0.0, 1.0)
        out[above] = gamma.ppf(Gx, a=alpha, loc=loc, scale=beta) - shift
    out = np.where(np.isnan(Hx_arr), np.nan, out)
    return float(out[0]) if is_scalar else out


# ======================================================================
# METODI DI STANDARDIZZAZIONE
# ======================================================================

def f_gamma(prec, stride, m, m_cal, tb1, tb2, fit_params=None):
    """SPI con Gamma a zero inflazionato.

    prec: serie mensile (n,) ; fit_params: (alpha, loc, beta, qq) gia' calibrati, oppure None.
    Ritorna (idmesi_all, spi, coef, params): params = (alpha, loc, beta, qq) se stimati qui, altrimenti None.
    """
    xbase, x, idmesi_all = _resolve_indices(prec, stride, m, m_cal, tb1, tb2)
    if xbase.size < 10:
        warnings.warn(f"Baseline SPI molto corta (n={xbase.size}): fit poco affidabile.",
                      RuntimeWarning, stacklevel=2)

    # frazione di zeri stimata sulla BASELINE (stesso campione del fit Gamma)
    xbase_valid = xbase[np.isfinite(xbase)]
    qq_baseline = float(np.sum(xbase_valid == 0) / xbase_valid.size) if xbase_valid.size else 0.0

    if fit_params is None:
        alpha, loc, beta = gamma.fit(xbase[xbase > 0], floc=0)
        qq = qq_baseline
    else:
        fit_params = tuple(np.ravel(fit_params))
        if len(fit_params) == 4:
            alpha, loc, beta, qq = (float(v) for v in fit_params)
        elif len(fit_params) == 3:
            alpha, loc, beta = (float(v) for v in fit_params)
            qq = qq_baseline
        else:
            raise ValueError(f"f_gamma: fit_params deve essere (alpha, loc, beta, qq), "
                             f"ricevuti {len(fit_params)} valori.")

    Hx = np.clip(gamma_cdf_zi(x, alpha, loc, beta, qq), PROB_CLIP, 1 - PROB_CLIP)
    spi = np.round(norm.ppf(Hx), 4)
    coef = _reverse_polyfit(spi, xbase, m_cal, idmesi_all, tb1, tb2, stride, m)
    return idmesi_all, spi, coef, (alpha, loc, beta, qq) if fit_params is None else None


def f_pearson3(balance, stride, m, m_cal, tb1, tb2, fit_params=None):
    """SPEI con Pearson III (dati reali, anche negativi). fit_params: (c, loc, scale).
    Ritorna (idmesi_all, spei, coef, params)."""
    xbase, x, idmesi_all = _resolve_indices(balance, stride, m, m_cal, tb1, tb2)
    if xbase.size < 10:
        warnings.warn(f"Baseline SPEI molto corta (n={xbase.size}): fit poco affidabile.",
                      RuntimeWarning, stacklevel=2)
    if fit_params is None:
        c, loc, scale = pearson3.fit(xbase[np.isfinite(xbase)])
    else:
        c, loc, scale = fit_params
    fx = np.clip(pearson3.cdf(x, skew=c, loc=loc, scale=scale), PROB_CLIP, 1 - PROB_CLIP)
    spei = np.round(norm.ppf(fx, loc=0, scale=1), 4)
    coef = _reverse_polyfit(spei, xbase, m_cal, idmesi_all, tb1, tb2, stride, m)
    return idmesi_all, spei, coef, (c, loc, scale) if fit_params is None else None


def f_gaussian(data, stride, m, m_cal, tb1, tb2, fit_params=None):
    """z-score sulla baseline: (x - media) / dev.std (ddof=0, come Drought-Scan).
    fit_params: [media, dev_std] gia' calcolati, oppure None.
    Ritorna (idmesi_all, zscore, [media, dev_std], params) ; params None se fit_params era dato."""
    xbase, x, idmesi_all = _resolve_indices(data, stride, m, m_cal, tb1, tb2)
    if fit_params is None:
        baseline_mean = np.nanmean(xbase)
        baseline_std = np.nanstd(xbase)
        out_params = [baseline_mean, baseline_std]
    else:
        baseline_mean, baseline_std = fit_params
        out_params = None
    zscore = (x - baseline_mean) / baseline_std if baseline_std != 0 else np.zeros_like(x)
    return idmesi_all, zscore, [baseline_mean, baseline_std], out_params


# nome breve -> metodo (per scegliere il metodo da stringa)
METODI = {"gamma": f_gamma, "pearson3": f_pearson3, "gaussian": f_gaussian}


# ======================================================================
# MOLTE SERIE INSIEME
# ======================================================================

def standardizza_serie(serie, m_cal, metodo=f_gamma, stride=1, m=1, tb1=None, tb2=None, n_min=None):
    """Applica un metodo (f_gamma, f_pearson3, f_gaussian o nome in METODI) a ogni colonna di `serie`.

    serie : (T,) oppure (T, S) allineata a m_cal (T, 2)
    tb1, tb2: baseline; di default tutto il periodo di m_cal
    n_min : minimo di valori validi in baseline per calcolare l'indice (default: nessuno)
    Ritorna (anni, indice, parametri):
      anni      : (Y,) anno di ogni valore dell'indice (il mese e' sempre m)
      indice    : (Y, S) oppure (Y,) se serie era 1D ; NaN per le serie escluse
      parametri : lista di S elementi con i params del fit (None per le serie escluse)
    """
    metodo = METODI[metodo] if isinstance(metodo, str) else metodo
    m_cal = np.asarray(m_cal, dtype=int)
    tb1 = int(m_cal[0, 1]) if tb1 is None else tb1
    tb2 = int(m_cal[-1, 1]) if tb2 is None else tb2
    x = np.asarray(serie, dtype=float)
    uni = x.ndim == 1
    x = x[:, None] if uni else x

    idmesi_all = _get_idmesi_all_with_fallback(m, int(m_cal[0, 1]), int(m_cal[-1, 1]), m_cal)
    anni = m_cal[idmesi_all, 1]
    indice = np.full((len(idmesi_all), x.shape[1]), np.nan)
    parametri = []
    for s in range(x.shape[1]):
        xbase, _, _ = _resolve_indices(x[:, s], stride, m, m_cal, tb1, tb2)
        if n_min is not None and np.isfinite(xbase).sum() < n_min:
            parametri.append(None)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _, ind, _, params = metodo(x[:, s], stride, m, m_cal, tb1, tb2)
        indice[:, s] = ind
        parametri.append(params)
    return anni, (indice[:, 0] if uni else indice), parametri


# ======================================================================
# DIAGNOSTICA DEL FIT (da Drought-Scan statistics.py, senza KDE)
# ======================================================================

def _cdf_mista(values, dist, params):
    """CDF del fit con la massa in zero per la gamma (stessa formula di f_gamma)."""
    values = np.asarray(values, dtype=float)
    if dist == "gaussian":
        return stats.norm.cdf(values, loc=params["mu"], scale=params["sigma"])
    if dist == "pearson3":
        return stats.pearson3.cdf(values, params["shape"], loc=params["loc"], scale=params["scale"])
    if dist == "gamma":
        with np.errstate(invalid="ignore"):
            return gamma_cdf_zi(values, params["shape"], params["loc"], params["scale"], params.get("qq", 0.0))
    raise ValueError(f"Distribuzione sconosciuta: '{dist}'")


def adatta_distribuzione(dati, dist="gamma"):
    """Adatta una distribuzione ('gaussian', 'gamma', 'pearson3') e ne misura la bonta'.

    Stesso fit dei metodi (gamma: zeri come massa in zero, MLE con loc=0 sui positivi).
    Ritorna dict: distribution, params, n_sample, KS_statistic, KS_p_value, AD_statistic,
    log_likelihood, AIC, k_params, error_percent (scarto medio % tra CDF del fit ed empirica).
    Il p-value KS e' INDICATIVO: i parametri sono stimati sugli stessi dati (effetto Lilliefors,
    p troppo alti). In Drought-Scan c'e' la correzione bootstrap.
    """
    dist = dist.lower()
    dataset = np.asarray(dati, dtype=float)
    dataset = dataset[np.isfinite(dataset)]

    if dist == "gamma":
        qq = float(np.mean(dataset == 0)) if dataset.size else 0.0
        positive = dataset[dataset > 0]
        if positive.size == 0:
            raise ValueError("La gamma richiede valori positivi.")
        shape, loc, scale = stats.gamma.fit(positive, floc=0)
        params = {"shape": shape, "loc": loc, "scale": scale, "qq": qq}
        D, p_ks = stats.kstest(dataset, lambda v: _cdf_mista(v, "gamma", params))
        ll_zero = (dataset.size - positive.size) * np.log(qq) if qq > 0 else 0.0
        ll_pos = float(np.sum(stats.gamma.logpdf(positive, shape, loc=loc, scale=scale)))
        ll_pos += positive.size * np.log(1 - qq) if qq < 1 else 0.0
        log_likelihood, k = float(ll_zero + ll_pos), 2       # loc fissato a 0: liberi solo shape e scale
    elif dist == "pearson3":
        shape, loc, scale = stats.pearson3.fit(dataset)
        params = {"shape": shape, "loc": loc, "scale": scale}
        D, p_ks = stats.kstest(dataset, "pearson3", args=(shape, loc, scale))
        log_likelihood, k = float(np.sum(stats.pearson3.logpdf(dataset, shape, loc=loc, scale=scale))), 3
    elif dist == "gaussian":
        mu, sigma = np.mean(dataset), np.std(dataset, ddof=0)
        if sigma == 0:
            raise ValueError("Il fit gaussiano richiede varianza non nulla.")
        params = {"mu": mu, "sigma": sigma}
        D, p_ks = stats.kstest(dataset, "norm", args=(mu, sigma))
        log_likelihood, k = float(np.sum(stats.norm.logpdf(dataset, loc=mu, scale=sigma))), 2
    else:
        raise ValueError(f"Distribuzione '{dist}' sconosciuta: 'gaussian', 'gamma', 'pearson3'.")

    x_sorted = np.sort(dataset)
    n = x_sorted.size
    F_theo = _cdf_mista(x_sorted, dist, params)
    F_emp = np.arange(1, n + 1) / n
    Fc = np.clip(F_theo, 1e-12, 1.0 - 1e-12)
    ii = np.arange(1, n + 1)
    a2 = float(-n - np.sum((2 * ii - 1) * (np.log(Fc) + np.log(1.0 - Fc[::-1]))) / n)
    return {
        "distribution": dist,
        "params": params,
        "n_sample": int(n),
        "KS_statistic": float(D),
        "KS_p_value": float(p_ks),
        "AD_statistic": a2,
        "log_likelihood": log_likelihood,
        "AIC": float(2 * k - 2 * log_likelihood),
        "k_params": k,
        "error_percent": 100.0 * float(np.mean(np.abs(F_theo - F_emp))),
    }
