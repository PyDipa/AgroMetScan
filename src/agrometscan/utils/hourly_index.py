# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Indici calcolati su base oraria a partire dal cubo (sole, zeri notturni, ETo)."""
import numpy as np
import pandas as pd

# ==================================================================
# SOLE E ZERI NOTTURNI
VARIABILI_LUCE = ["Radiazione totale oraria", "Radiazione fot. att.totale oraria", "Eliofania oraria"]


def elevazione_sole(t_utc, lat, lon):
    """Elevazione del sole (gradi) al centro dell'ora. t_utc: istanti di INIZIO ora in UTC."""
    t = pd.DatetimeIndex(t_utc)
    ore = t.hour.values + 0.5                     # centro dell'ora, se il timestamp e' l'inizio
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + t.dayofyear.values) / 365)
    h = np.deg2rad(15 * (ore + lon / 15 - 12))    # senza equazione del tempo: errore < 20 min
    la = np.deg2rad(lat)
    return np.rad2deg(np.arcsin(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(h)))


def riempi_notte_con_zero(cubo, soglia=-10.0, ok_min=0.5):
    """Di notte radiazione ed eliofania valgono 0 per ragioni fisiche: scrive 0 nelle ore
    mancanti con il sole sotto `soglia` gradi (-10, non 0, per l'errore della formula solare).
    Modifica cubo.dati sul posto e ritorna il numero di ore riempite.
    Si riempie solo tra il primo e l'ultimo dato di ogni stazione e solo se, nelle ore di luce
    (sole sopra 10 gradi) di quell'intervallo, almeno `ok_min` delle ore e' valido: una stazione
    senza il sensore non riceve zeri. Si guarda la luce perche' alcune stazioni (e l'eliofania)
    hanno NaN di notte per costruzione, e avrebbero circa il 50% di ore valide in tutto."""
    t = pd.DatetimeIndex(cubo.tempi)
    riempite = 0
    for nome in VARIABILI_LUCE:
        i = cubo.indice_variabile(nome)
        for j in range(len(cubo.cod_stazione)):
            x = cubo.dati[:, i, j]                                      # vista: scrivere qui scrive nel cubo
            ok = np.isfinite(x)
            if not ok.any():
                continue
            primo, ultimo = ok.argmax(), len(ok) - ok[::-1].argmax()
            el = elevazione_sole(t[primo:ultimo], cubo.meta["lat"][j], cubo.meta["lon"][j])
            if ok[primo:ultimo][el > 10].mean() < ok_min:
                continue
            vuoto = ~ok[primo:ultimo] & (el < soglia)
            x[primo:ultimo][vuoto] = 0
            riempite += int(vuoto.sum())
    return riempite


# ==================================================================
# PENMAN-MONTEITH FAO 56
LZ_E    = 0.0   # meridiano del fuso dei timestamp (E): UTC -> 0 ; CET fisso -> 15 (VERIFICATO: 0)
T_OFF_H = 0.5   # il timestamp del cubo e' l'INIZIO dell'ora: istante centrale = inizio + 0.5 h
                # (con timestamp a FINE ora sarebbe -0.5)


def eto_fao56_oraria(cubo, lz_e=LZ_E, t_off_h=T_OFF_H):
    """ETo FAO-56 Penman-Monteith oraria (mm/h) per tutte le stazioni del cubo.

    Ritorna (ETo, Ra, Rso), ciascuno con shape (tempo, stazioni).
    """
    # --- metadati allineati all'asse stazioni del cubo ---
    lon = cubo.meta["lon"]
    lat = cubo.meta["lat"]
    z   = cubo.meta["alt"]

    Tm = cubo.dati[:, cubo.indice_variabile("Temperatura media oraria a 2 m"), :]
    RH = np.clip(cubo.dati[:, cubo.indice_variabile("Umidità relativa aria a 2 m media oraria"), :], 0, 100)
    u2 = np.maximum(cubo.dati[:, cubo.indice_variabile("Velocità del vento a 2 m media scalare oraria"), :], 0.5)    # m/s; floor 0.5 (FAO-56, p.63)
    P = cubo.dati[:, cubo.indice_variabile("Pressione atmosferica media oraria alla quota staz."), :] / 10.0  # hPa -> kPa
    Rs = cubo.dati[:, cubo.indice_variabile("Radiazione totale oraria"), :] / 1000.0  # kJ/m2 -> MJ/m2

    # --- psicrometria ---
    es = 0.6108 * np.exp(17.27*Tm/(Tm + 237.3))
    ea = es * RH/100.0
    Delta = 4098.0*es/(Tm + 237.3)**2
    gamma = 0.665e-3 * P

    # --- tempo solare: istante a metà dell'intervallo di integrazione ---
    tmid = pd.DatetimeIndex(cubo.tempi) + pd.Timedelta(hours=t_off_h)
    J = tmid.dayofyear.values[:, None].astype(float)
    t = (tmid.hour + tmid.minute/60).values[:, None]
    phi = np.deg2rad(lat)[None, :]
    dr  = 1 + 0.033*np.cos(2*np.pi*J/365)
    dec = 0.409*np.sin(2*np.pi*J/365 - 1.39)
    b   = 2*np.pi*(J - 81)/364
    Sc  = 0.1645*np.sin(2*b) - 0.1255*np.cos(b) - 0.025*np.sin(b)
    om  = np.pi/12*(t + 0.06667*(lon[None, :] - lz_e) + Sc - 12)
    oms = np.arccos(np.clip(-np.tan(phi)*np.tan(dec), -1, 1))
    om1 = np.clip(om - np.pi/24, -oms, oms)
    om2 = np.clip(om + np.pi/24, -oms, oms)
    Ra = 12*60/np.pi*0.0820*dr*((om2-om1)*np.sin(phi)*np.sin(dec)
         + np.cos(phi)*np.cos(dec)*(np.sin(om2)-np.sin(om1)))
    Ra = np.maximum(Ra, 0)

    # --- radiazione netta ---
    Rso = (0.75 + 2e-5*z[None, :])*Ra
    sinb = np.sin(phi)*np.sin(dec) + np.cos(phi)*np.cos(dec)*np.cos(om)
    day = (sinb > 0.2) & (Rso > 0)
    ratio = np.where(day, Rs/np.where(Rso > 0, Rso, np.nan), np.nan)
    ratio = np.clip(ratio, 0.3, 1.0)
    ratio = pd.DataFrame(ratio).ffill().bfill().fillna(0.6).values   # notte = ultimo valore diurno
    Rnl = 2.043e-10*(Tm + 273.16)**4*(0.34 - 0.14*np.sqrt(ea))*(1.35*ratio - 0.35)
    Rn  = 0.77*Rs - Rnl
    G   = np.where(Rn > 0, 0.1*Rn, 0.5*Rn)

    # --- Penman-Monteith orario, Eq. 53 (mm/h) ---
    ETo = (0.408*Delta*(Rn - G) + gamma*37.0/(Tm + 273.0)*u2*(es - ea)) \
          / (Delta + gamma*(1 + 0.34*u2))
    return np.maximum(ETo, 0.0), Ra, Rso
