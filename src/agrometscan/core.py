"""Cube: array NumPy (tempo, variabile, stazione) + etichette + metadati.

Gli indici numerici vivono solo qui: dall'esterno si accede per NOME.
"""
import numpy as np


class Cube:
    def __init__(self, data, times, variables, stations, meta=None, stamp="end"):
        """
        data      : ndarray (T, V, S)
        times     : datetime64 (T,), asse orario regolare
        variables : sequenza di nomi (V,)
        stations  : sequenza di codici (S,)
        meta      : dict {'lat':(S,), 'lon':(S,), 'alt':(S,)} opzionale
        stamp     : 'end' = timestamp a FINE ora (il valore delle 01:00
                    rappresenta 00:00-01:00); 'start' = inizio ora.
        """
        data = np.asarray(data)
        times = np.asarray(times).astype("datetime64[ns]")
        if data.shape != (len(times), len(variables), len(stations)):
            raise ValueError(
                f"shape {data.shape} incoerente con assi "
                f"({len(times)}, {len(variables)}, {len(stations)})"
            )
        if len(set(variables)) != len(variables):
            raise ValueError("nomi di variabile duplicati")
        if len(set(stations)) != len(stations):
            raise ValueError("codici stazione duplicati")
        if stamp not in ("end", "start"):
            raise ValueError("stamp deve essere 'end' o 'start'")
        self.data = data
        self.times = times
        self.variables = list(variables)
        self.stations = np.asarray(stations)
        self.meta = {k: np.asarray(v, dtype=float) for k, v in (meta or {}).items()}
        self.stamp = stamp
        self._vidx = {v: i for i, v in enumerate(self.variables)}
        self._sidx = {int(s): i for i, s in enumerate(self.stations)}

    # --- accesso per nome -------------------------------------------------
    def var_index(self, name):
        try:
            return self._vidx[name]
        except KeyError:
            raise KeyError(f"Variabile '{name}' assente nel cubo") from None

    def station_index(self, stations=None):
        if stations is None:
            return np.arange(len(self.stations))
        stations = np.atleast_1d(stations)
        try:
            return np.array([self._sidx[int(s)] for s in stations])
        except KeyError as e:
            raise KeyError(f"Stazione {e} assente nel cubo") from None

    def get(self, var, stations=None, start=None, end=None):
        """Serie (T', S') float32 di una variabile; start/end opzionali (datetime64)."""
        sl = np.ones(len(self.times), bool)
        if start is not None:
            sl &= self.times >= np.datetime64(start)
        if end is not None:
            sl &= self.times < np.datetime64(end)
        return self.data[sl][:, self.var_index(var), :][:, self.station_index(stations)]

    @property
    def period_times(self):
        """Istante di INIZIO dell'intervallo a cui il valore si riferisce.
        Serve ad assegnare il dato al giorno/mese giusto."""
        if self.stamp == "end":
            return self.times - np.timedelta64(1, "h")
        return self.times

    def __repr__(self):
        return (f"Cube(T={len(self.times)}, V={len(self.variables)}, "
                f"S={len(self.stations)}, stamp='{self.stamp}')")
