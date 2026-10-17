from .core import Cubo
from .catalog import (SpecVariabile, leggi_specifica, SPECIFICHE, VARIABILI_CUBO,
                      variabili_senza_specifica)
from .utils.aggregation import aggrega, mensile_per_anno
from .utils.quality import analisi_buchi, analisi_buchi_stratificata, elenco_buchi
from .utils.statistics import statistiche_profilo_mensile
from .utils.plotting import plot_mappa_stazioni
from .utils.hourly_index import eto_fao56_oraria
from .utils.data_io import (imposta_percorsi, leggi_percorsi, setup_data, carica_cubo,
                            importa_anno, anni_disponibili)

__all__ = [
    "Cubo", "SpecVariabile", "leggi_specifica", "SPECIFICHE", "VARIABILI_CUBO",
    "variabili_senza_specifica",
    "aggrega", "mensile_per_anno", "analisi_buchi", "analisi_buchi_stratificata", "elenco_buchi", "statistiche_profilo_mensile",
    "plot_mappa_stazioni",
    "eto_fao56_oraria",
    "imposta_percorsi", "leggi_percorsi", "setup_data", "carica_cubo", "importa_anno",
    "anni_disponibili",
]
