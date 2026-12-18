# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Catalogo: variabili del cubo e specifiche di aggregazione.

VARIABILI_CUBO è la lista delle variabili (seconda dimensione del cubo - le colonne);
>> Sono le variabili ARSIAL selezionate dalla libreria.
l'ordine è fisso e identico in tutti i cubi annuali (le variabili assenti in un anno restano NaN).

SPECIFICHE è un dizionario contiene (nome,unità,regola di aggregazione) delle VARIABILI_CUBO
la regola di aggregazione è nota. Per le altre leggi_specifica() da' errore: meglio fermarsi che
aggregare nel modo sbagliato in silenzio (vedi variabili_senza_specifica()).
"""
from dataclasses import dataclass

# Nomi ufficiali Arsial (stessi della colonna 'Descrizione grandezza').
VARIABILI_CUBO = [
    "Bagnatura fogliare oraria",
    "Direzione del vento a 2 m media scalare nell'ora",
    "Direzione del vento a 2 m media vettoriale nell'ora",
    "Direzione prevalente oraria a 2 m",
    "Durata della precipitazione intensa oraria",
    "Eliofania oraria",
    "Livello massimo diga nell'ora",
    "Livello minimo diga nell'ora",
    "Precipitazione oraria",
    "Pressione atmosferica media oraria alla quota staz.",
    "Radiazione fot. att.totale oraria",
    "Radiazione totale oraria",
    "Temperatura massima oraria a 2 m",
    "Temperatura media oraria a 2 m",
    "Temperatura minima oraria a 2 m",
    "Temperatura terreno media oraria a -10 cm",
    "Temperatura terreno media oraria a -30 cm",
    "Temperatura terreno media oraria a -50 cm",
    "Temperatura terreno media oraria a -70 cm",
    "Umidità del terreno media oraria -10 cm",
    "Umidità relativa aria a 2 m media oraria",
    "Velocità del vento a 2 m media scalare oraria",
    "Velocità del vento a 2 m media vettoriale oraria",
    "Vento sfilato a 2 m orario",
    # variabile DERIVATA (non e' nei grezzi): la calcola importa_anno con hourly_index.eto_fao56_oraria
    "ETo FAO56",
]

# uso dataclass: una classe pensata per contenere dati: qui la definiscono
# poi la usero per popolare SPECIFICHE
@dataclass(frozen=True) #frozen=True rende l'oggetto immutabile
class SpecVariabile:
    nome: str
    unita: str
    aggregazione: str  # 'somma' | 'media' | 'max' | 'min'

    # uso __post_init__ del dataclass per una banale verifica.
    def __post_init__(self):
        if self.aggregazione not in ("somma", "media", "max", "min"):
            raise ValueError(f"aggregazione non valida per {self.nome}: {self.aggregazione}")


_SPECIFICHE = [
    SpecVariabile("Precipitazione oraria", "mm", "somma"),
    SpecVariabile("ETo FAO56", "mm", "somma"),
    SpecVariabile("Eliofania oraria", "min", "somma"),
    SpecVariabile("Durata della precipitazione intensa oraria", "min", "somma"),
    SpecVariabile("Bagnatura fogliare oraria", "min", "somma"),
    SpecVariabile("Temperatura media oraria a 2 m", "degC", "media"),
    SpecVariabile("Temperatura massima oraria a 2 m", "degC", "max"),
    SpecVariabile("Temperatura minima oraria a 2 m", "degC", "min"),
    SpecVariabile("Umidità relativa aria a 2 m media oraria", "%", "media"),
    SpecVariabile("Pressione atmosferica media oraria alla quota staz.", "hPa", "media"),
    SpecVariabile("Radiazione totale oraria", "kJ/m2", "somma"),
    SpecVariabile("Radiazione fot. att.totale oraria", "kJ/m2", "somma"),
    SpecVariabile("Velocità del vento a 2 m media scalare oraria", "m/s", "media"),
    SpecVariabile("Velocità del vento a 2 m media vettoriale oraria", "m/s", "media"),
    SpecVariabile("Temperatura terreno media oraria a -10 cm", "degC", "media"),
    SpecVariabile("Temperatura terreno media oraria a -30 cm", "degC", "media"),
    SpecVariabile("Temperatura terreno media oraria a -50 cm", "degC", "media"),
    SpecVariabile("Temperatura terreno media oraria a -70 cm", "degC", "media"),
    SpecVariabile("Umidità del terreno media oraria -10 cm", "%", "media"),
]

SPECIFICHE = {s.nome: s for s in _SPECIFICHE}


def leggi_specifica(nome):
    """Specifica di una variabile; errore esplicito se non catalogata."""
    try:
        return SPECIFICHE[nome]
    except KeyError:
        raise KeyError(
            f"Variabile '{nome}' senza specifica di aggregazione nel catalogo: "
            "aggiungere una SpecVariabile (unita' e regola)."
        ) from None


def variabili_senza_specifica():
    """Variabili del cubo per cui manca ancora la specifica (direzioni del vento,
    livelli diga, vento sfilato): unita' e regola vanno decise."""
    return [v for v in VARIABILI_CUBO if v not in SPECIFICHE]
