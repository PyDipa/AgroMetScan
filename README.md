# AgroMetScan

Libreria Python per leggere, organizzare e controllare i dati orari di una rete di stazioni agrometeorologiche.
È nata per la rete ARSIAL del Lazio e ne legge il formato di consegna.

> **Bozza.** I punti segnati con **[DA COMPLETARE]** vanno chiusi prima della pubblicazione.

## Cosa fa

- importa i file grezzi e li organizza in un cubo (tempo, variabile, stazione), salvato in un file NetCDF per anno;
- estrae serie, aggrega a giorno e mese con regole di completezza, disegna mappe e profili mensili;
- analizza i dati mancanti: quanti, dove, quando e per quali sensori;
- calcola l'evapotraspirazione di riferimento oraria (FAO-56) e il Fire Weather Index;
- calcola indici standardizzati (SPI, SPEI, z-score);
- confronta le stazioni con dataset su griglia (ERA5-Land, E-OBS, Berkeley Earth, BIGBANG) e cerca salti e tendenze.

## I dati non sono inclusi

Questo repository contiene **solo codice**, oltre al confine del Lazio. I dati delle stazioni appartengono ad ARSIAL e non sono
distribuiti qui: per averli bisogna rivolgersi ad [ARSIAL](https://www.arsial.it).

## Installazione

Serve Python 3.10 o più recente. Dalla cartella del repository:

```bash
pip install .
```

## Primi passi

```python
import agrometscan as ams

# una volta sola: le cartelle di lavoro
ams.imposta_percorsi(grezzi="/percorso/grezzi", dati="/percorso/nc",
                     esterni="/percorso/esterni", analisi="/percorso/analisi")   # questi due sono facoltativi
ams.setup_data()

# ogni volta che si lavora
cubo = ams.carica_cubo()
cubo.mappa_stazioni()
periodi, pioggia, frac_valida = ams.aggrega(cubo, "Precipitazione oraria", frequenza="M")
```

I percorsi sono salvati in `config.json`, dentro il pacchetto installato. Per tenerlo altrove, indicare il file nella variabile
d'ambiente `AGROMETSCAN_CONFIG`.

La guida completa è in `docs/html/index.html` (da aprire nel browser); per cominciare c'è anche `docs/guida_primo_avvio.md`.

## Origine del codice

### Il modulo che viene da DroughtScan

`src/agrometscan/utils/standardizzazione.py` (SPI, SPEI, z-score e verifica del fit) **non è nato in questo progetto**: è un porting da
[DroughtScan](https://github.com/PyDipa/DroughtScan), libreria preesistente per l'analisi della siccità.

- **File di partenza:** `drought_scan/utils/drought_indices.py` e `drought_scan/utils/statistics.py`.
- **Autori di DroughtScan:** Arianna Di Paola, Leandro Rocchi, Massimiliano Pasqui.
- **Licenza:** GPL-3.0-or-later. Per questo tutta AgroMetScan ha la stessa licenza. Gli avvisi originali sono in testa al file.
- **Cosa resta uguale:** metodo, formule e convenzioni.
- **Cosa cambia:** solo le funzioni che servono qui, nomi in italiano, calcolo su molte serie insieme.
- **Da citare:** [10.5281/zenodo.17318415](https://doi.org/10.5281/zenodo.17318415).

### Il resto

Il resto di `src/agrometscan/` è codice nuovo, sviluppato per questo progetto. Alcuni metodi seguono pubblicazioni note: ETo oraria da
FAO-56 (Allen et al., 1998); Fire Weather Index da Van Wagner e Pickett (1985), Forestry Technical Report 33; test SNHT da
Alexandersson (1986). Il confine del Lazio è un dato di terzi (Istat).

## Confini del Lazio

`src/agrometscan/shapefiles/lazio.*` contiene il confine della regione.

- **Fonte:** Istat, *Confini delle unità amministrative a fini statistici*, versione del **[DA COMPLETARE: anno dei confini Istat]**,
  <https://www.istat.it/classificazione/confini-delle-unita-amministrative-a-fini-statistici/>.
- **Licenza:** [Creative Commons Attribuzione 4.0](https://creativecommons.org/licenses/by/4.0/deed.it)
  ([note legali Istat](https://www.istat.it/note-legali/)). Non segue la licenza del codice.
- **Modifiche:** estratta la sola regione Lazio e convertite le coordinate in latitudine e longitudine (WGS 84).

## Autori e contesto

Autrice: Arianna Di Paola, Consiglio Nazionale delle Ricerche, Istituto per la BioEconomia (CNR-IBE).

> **[DA COMPLETARE: altri autori, ORCID]**

Accordo Operativo ARSIAL – CNR-IBE (2026), nell'ambito dell'Accordo Quadro CNR–ARSIAL.

## Licenza

Copyright (C) 2026 CNR-IBE e ARSIAL. Autrice: Arianna Di Paola.

> **TODO: titolarità del copyright da confermare con l'ufficio TT del CNR.**

AgroMetScan è software libero, distribuito con licenza [GNU GPL, versione 3 o successiva](LICENSE) (`GPL-3.0-or-later`), senza
alcuna garanzia. I confini del Lazio hanno la loro licenza, indicata sopra.

## Come citare

Vedi `CITATION.cff`.
