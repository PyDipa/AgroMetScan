# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cubo: array NumPy (tempo, variabile, stazione) + etichette + metadati.

Gli indici numerici vivono solo qui: dall'esterno si accede per NOME.
"""
import numpy as np


class Cubo:
    def __init__(self, dati, tempi, variabili, cod_stazione, meta=None, attributi=None):
        """
        dati         : ndarray (T, V, S)
        tempi        : datetime64 (T,), asse orario regolare. Timestamp = INIZIO dell'ora:
                       il valore delle 14:00 e' quello dell'intervallo 14:00-15:00
        variabili    : sequenza di nomi (V,)
        cod_stazione : sequenza (S,) dei codici NATIVI delle stazioni
                       (non posizioni 0..S-1: per quelle vedi indice_stazione)
        meta         : dict {'lat':(S,), 'lon':(S,), 'alt':(S,)} opzionale
        attributi    : dict di informazioni accessorie (provincia, anni, ...)
        """
        dati = np.asarray(dati)
        tempi = np.asarray(tempi).astype("datetime64[ns]")
        if dati.shape != (len(tempi), len(variabili), len(cod_stazione)):
            raise ValueError(
                f"shape {dati.shape} incoerente con assi "
                f"({len(tempi)}, {len(variabili)}, {len(cod_stazione)})"
            )
        if len(set(variabili)) != len(variabili):
            raise ValueError("nomi di variabile duplicati")
        if len(set(cod_stazione)) != len(cod_stazione):
            raise ValueError("codici stazione duplicati")
        self.dati = dati
        self.tempi = tempi
        self.variabili = list(variabili)
        self.cod_stazione = np.asarray(cod_stazione)
        self.meta = {k: np.asarray(v, dtype=float) for k, v in (meta or {}).items()}
        self.attributi = dict(attributi or {})
        self._vidx = {v: i for i, v in enumerate(self.variabili)}
        self._sidx = {int(s): i for i, s in enumerate(self.cod_stazione)}

    # --- accesso per nome -------------------------------------------------
    def indice_variabile(self, nome):
        try:
            return self._vidx[nome]
        except KeyError:
            raise KeyError(f"Variabile '{nome}' assente nel cubo") from None

    def indice_stazione(self, stazioni=None):
        """Posizione (0..S-1) nel cubo dei codici stazione indicati."""
        if stazioni is None:
            return np.arange(len(self.cod_stazione))
        stazioni = np.atleast_1d(stazioni)
        try:
            return np.array([self._sidx[int(s)] for s in stazioni])
        except KeyError as e:
            raise KeyError(f"Stazione {e} assente nel cubo") from None

    def estrai(self, variabile, stazioni=None, inizio=None, fine=None):
        """Serie (T', S') float32 di una variabile; inizio/fine opzionali (fine esclusa)."""
        sl = np.ones(len(self.tempi), bool)
        if inizio is not None:
            sl &= self.tempi >= np.datetime64(inizio)
        if fine is not None:
            sl &= self.tempi < np.datetime64(fine)
        return self.dati[sl][:, self.indice_variabile(variabile), :][:, self.indice_stazione(stazioni)]

    # --- grafici (la logica sta in utils/plotting.py) ---------------------
    def mappa_stazioni(self, **kw):
        """Mappa del Lazio con le stazioni. Argomenti: vedi plot_mappa_stazioni."""
        from .utils.plotting import plot_mappa_stazioni
        return plot_mappa_stazioni(self, **kw)

    def mappa_disponibilita(self, **kw):
        """Mappa con colore = anni di serie e forma = set di variabili. Argomenti: vedi plot_mappa_disponibilita."""
        from .utils.plotting import plot_mappa_disponibilita
        return plot_mappa_disponibilita(self, **kw)

    def profilo_mensile(self, variabile, stazioni=None, unisci_stazioni=True, forza_plot=False,
                        evidenzia_anni=None, ax=None, frac_min=0.8, n_min=5, titolo=None):
        """Profilo mensile di una variabile (media o cumulato mensile, regola dal catalogo).

        COSA DISEGNA. Dipende da quanti valori mensili ci sono per ciascun mese, cioe' da
        anni x stazioni uniti (es. 5 stazioni x 1 anno = 5; 1 stazione x 8 anni = 8;
        2 stazioni x 3 anni = 6). Un valore mensile e' la media o il cumulato del mese
        (regola dal catalogo) di una stazione in un anno.
          - almeno n_min valori (default 5): un'unica distribuzione con
              * mediana: linea grigia spessa;
              * banda 25-75 percentile (grigio) e banda 10-90 percentile (grigio chiaro);
            sopra si possono tracciare fino a 3 anni con evidenzia_anni.
          - meno di n_min valori: troppo pochi per i percentili, quindi una linea per ogni
            anno, con la legenda degli anni. Con piu' stazioni, il valore di un anno in un
            mese e' la mediana tra le stazioni.

        TITOLO. Dice cosa e' stato unito, ad esempio:
          'stazione 38, 8 anni uniti (2018-2025), n per mese: 8-8'    (anni uniti)
          '5 stazioni unite, anno 2024, n per mese: 5-5'              (stazioni unite)
          '3 stazioni unite, 2 anni uniti (2024-2025), n per mese: 6-6'  (entrambi)
          'stazione 38, un anno per linea'                            (poche osservazioni)
        'n per mese' e' il numero di valori mensili usati per ciascun mese (minimo-massimo);
        si contano solo le stazioni che hanno almeno un dato. Con titolo= si sostituisce.

        variabile       : nome della variabile (deve essere in SPECIFICHE)
        stazioni        : lista di codici stazione; None = tutte
        unisci_stazioni : True = un solo grafico con le stazioni unite (pooling);
                          False = una figura per stazione, al massimo 5 (vedi forza_plot)
        forza_plot      : con unisci_stazioni=False e piu' di 5 stazioni, True fa una figura per
                          ciascuna (attenzione alla RAM); False si ferma alle prime 5 e avvisa
        evidenzia_anni  : lista di anni (max 3) da tracciare sopra le bande; usata solo quando
                          si disegnano mediana e percentili (altrimenti gli anni sono gia' linee)
        ax              : assi su cui disegnare (solo se la figura e' una); None = nuova figura
        frac_min        : frazione minima di ore valide perche' un mese sia valido
        n_min           : numero minimo di valori per mese per usare mediana e percentili
        titolo          : titolo al posto di quello automatico

        Ritorna una Figure (unisci_stazioni=True) o la lista delle Figure (unisci_stazioni=False).
        """
        from .utils.plotting import plot_profilo_mensile, MAX_FIGURE    # il disegno sta li'

        if unisci_stazioni:
            return plot_profilo_mensile(self, variabile, stazioni, ax, frac_min, n_min,
                                        evidenzia_anni, titolo)

        # una figura per stazione
        codici = self.cod_stazione if stazioni is None else np.atleast_1d(stazioni)
        if len(codici) > MAX_FIGURE and not forza_plot:
            print(f"Attenzione: {len(codici)} stazioni, faccio solo le prime {MAX_FIGURE} per non "
                  "aprire troppe figure (forza_plot=True per farle tutte)")
            codici = codici[:MAX_FIGURE]
        if ax is not None and len(codici) > 1:
            raise ValueError("ax e' valido solo per una figura: con piu' stazioni lascia ax=None")
        return [plot_profilo_mensile(self, variabile, [int(c)], ax, frac_min, n_min,
                                     evidenzia_anni, titolo) for c in codici]

    def __repr__(self):
        return (f"Cubo(T={len(self.tempi)}, V={len(self.variabili)}, "
                f"S={len(self.cod_stazione)})")
