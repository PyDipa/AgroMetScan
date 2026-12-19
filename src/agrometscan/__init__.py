# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
from .core import Cubo
from .catalog import (SpecVariabile, leggi_specifica, SPECIFICHE, VARIABILI_CUBO,
                      variabili_senza_specifica)
from .utils.aggregation import aggrega, mensile_per_anno
from .utils.quality import (analisi_buchi, analisi_buchi_stratificata, elenco_buchi,
                                 nan_per_elevazione, concentrazione_buchi, gruppi_sensori, energia_persa_giorni)
from .utils.statistics import statistiche_profilo_mensile
from .utils.plotting import (plot_mappa_stazioni, plot_mappa_disponibilita, plot_mancanti_mensili,
                             plot_tipi_buchi, plot_ora_mese, plot_concentrazione_stazioni, VARIABILI_BUCHI)
from .utils.hourly_index import eto_fao56_oraria, riempi_notte_con_zero, elevazione_sole
from .utils.data_io import (imposta_percorsi, leggi_percorsi, controlla_file, setup_data, carica_cubo,
                            importa_anno, leggi_siarl, anni_disponibili)
from .utils.standardizzazione import (f_gamma, f_pearson3, f_gaussian, standardizza_serie, calendario_mensile,
                                      calendario_annuale, adatta_distribuzione)
from .utils.spaziale import pesi_poligoni, media_su_poligoni
from .utils.sintetico import crea_cubo_sintetico

__all__ = [
    "Cubo", "SpecVariabile", "leggi_specifica", "SPECIFICHE", "VARIABILI_CUBO",
    "variabili_senza_specifica",
    "aggrega", "mensile_per_anno", "analisi_buchi", "analisi_buchi_stratificata", "elenco_buchi",
    "nan_per_elevazione", "concentrazione_buchi", "gruppi_sensori", "energia_persa_giorni", "statistiche_profilo_mensile",
    "plot_mappa_stazioni", "plot_mappa_disponibilita", "plot_mancanti_mensili", "plot_tipi_buchi",
    "plot_ora_mese", "plot_concentrazione_stazioni", "VARIABILI_BUCHI",
    "eto_fao56_oraria", "riempi_notte_con_zero", "elevazione_sole",
    "imposta_percorsi", "leggi_percorsi", "controlla_file", "setup_data", "carica_cubo", "importa_anno", "leggi_siarl",
    "anni_disponibili", "crea_cubo_sintetico",
    "f_gamma", "f_pearson3", "f_gaussian", "standardizza_serie", "calendario_mensile", "calendario_annuale",
    "adatta_distribuzione", "pesi_poligoni", "media_su_poligoni",
]
