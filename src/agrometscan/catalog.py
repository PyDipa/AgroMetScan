"""Catalogo: specifiche delle variabili (unità, regola di aggregazione).

Le variabili sono identificate dal NOME ufficiale Arsial (stesso usato nel
NetCDF prodotto dallo script di import). La regola di aggregazione dice come
passare dall'orario a scale più lunghe: 'sum' per i cumulati, 'mean' per le
medie, 'max'/'min' per gli estremi.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class VariableSpec:
    name: str
    unit: str
    agg: str  # 'sum' | 'mean' | 'max' | 'min'

    def __post_init__(self):
        if self.agg not in ("sum", "mean", "max", "min"):
            raise ValueError(f"agg non valida per {self.name}: {self.agg}")


_SPECS = [
    VariableSpec("Precipitazione oraria", "mm", "sum"),
    VariableSpec("ETo FAO56", "mm", "sum"),
    VariableSpec("Eliofania oraria", "min", "sum"),
    VariableSpec("Durata della precipitazione intensa oraria", "min", "sum"),
    VariableSpec("Bagnatura fogliare oraria", "min", "sum"),
    VariableSpec("Temperatura media oraria a 2 m", "degC", "mean"),
    VariableSpec("Temperatura massima oraria a 2 m", "degC", "max"),
    VariableSpec("Temperatura minima oraria a 2 m", "degC", "min"),
    VariableSpec("Umidità relativa aria a 2 m media oraria", "%", "mean"),
    VariableSpec("Pressione atmosferica media oraria alla quota staz.", "hPa", "mean"),
    VariableSpec("Radiazione totale oraria", "kJ/m2", "sum"),
    VariableSpec("Radiazione fot. att.totale oraria", "kJ/m2", "sum"),
    VariableSpec("Velocità del vento a 2 m media scalare oraria", "m/s", "mean"),
    VariableSpec("Velocità del vento a 2 m media vettoriale oraria", "m/s", "mean"),
    VariableSpec("Temperatura terreno media oraria a -10 cm", "degC", "mean"),
    VariableSpec("Temperatura terreno media oraria a -30 cm", "degC", "mean"),
    VariableSpec("Temperatura terreno media oraria a -50 cm", "degC", "mean"),
    VariableSpec("Temperatura terreno media oraria a -70 cm", "degC", "mean"),
    VariableSpec("Umidità del terreno media oraria -10 cm", "%", "mean"),
]

SPECS = {s.name: s for s in _SPECS}


def get_spec(name):
    """Restituisce la specifica; errore esplicito se la variabile non è catalogata
    (meglio fermarsi che aggregare nel modo sbagliato in silenzio)."""
    try:
        return SPECS[name]
    except KeyError:
        raise KeyError(
            f"Variabile '{name}' non presente nel catalogo: "
            "aggiungere una VariableSpec con regola di aggregazione."
        ) from None
