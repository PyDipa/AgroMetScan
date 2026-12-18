# AgroMetScan – Guida al primo avvio

Questa guida spiega come iniziare a usare la libreria `agrometscan`: come indicare dove sono i dati, come importarli, cosa contiene il cubo e come guardarci dentro.

Per il controllo di qualità dei dati vedi `docs/html/qualita-strumenti.html`.

## 1. Cosa fa la libreria

I dati delle stazioni agrometeorologiche ARSIAL (Lazio) arrivano come tanti file di testo, uno per stazione e per anno. La libreria:

1. legge i file grezzi e i metadati (nome variabili, coordinate delle stazioni);
2. li organizza in un **cubo** di numeri con tre assi: tempo, variabile, stazione;
3. salva il cubo su disco, un file `.nc` per anno (formato NetCDF);
4. ricarica i file `.nc` quando serve, in pochi secondi;
5. offre funzioni per estrarre i dati, fare mappe, grafici e controlli di qualità.

Gli import dei grezzi si fanno **una volta sola**. Dopo si lavora sempre sui `.nc`.

## 2. Installazione

Dalla cartella principale del progetto:

```bash
pip install -e .
```

Serve Python 3.10 o più recente. Le librerie necessarie (numpy, pandas, matplotlib, xarray, netCDF4, geopandas) vengono installate in automatico.

Nel codice si importa così:

```python
import agrometscan as ams
```

## 3. Impostare i percorsi

La libreria usa quattro cartelle. Le prime due servono sempre, le altre sono facoltative.

| Cartella | Cosa contiene |
|---|---|
| `grezzi` | I dati ARSIAL originali. Dentro ci sono le sottocartelle `2000/`, `2001/`, ... una per anno. |
| `dati` | Dove la libreria scrive i file `.nc`. Se non esiste viene creata. |
| `esterni` | Facoltativa. Altri dataset, per esempio quelli da confrontare con le stazioni. |
| `analisi` | Facoltativa. Tabelle e risultati delle analisi. |

Se `esterni` e `analisi` non sono impostate, la libreria usa due cartelle con questi nomi **accanto a** `dati`
(per esempio `/lavoro/esterni` e `/lavoro/analisi` se `dati` è `/lavoro/nc`). Non le crea.

Si impostano una volta sola:

```python
ams.imposta_percorsi(
    grezzi="/percorso/dei/dati/grezzi",
    dati="/percorso/dove/salvare/i/nc",
    esterni="/percorso/altri/dataset",      # facoltativo
    analisi="/percorso/dei/risultati",      # facoltativo
)
```

I percorsi vengono salvati nel file `src/agrometscan/utils/config.json`. Dalla volta dopo non serve ripeterli.
Questo file contiene percorsi personali: non va messo su git (è già in `.gitignore`).

Per tenere il file altrove, per esempio nella cartella del proprio progetto, indicarne il percorso completo nella variabile
d'ambiente `AGROMETSCAN_CONFIG` prima di avviare Python. Così resta al suo posto anche se si reinstalla la libreria.

Per controllare cosa è salvato:

```python
ams.leggi_percorsi()      # {'grezzi': ..., 'dati': ..., 'esterni': ..., 'analisi': ...}
```

Puoi cambiare un percorso solo, ad esempio `ams.imposta_percorsi(dati="/altra/cartella")`. Gli altri già impostati restano come sono.

### Come devono essere i grezzi

Ogni cartella anno contiene:

- i file `*.txt` con le misure (formato a colonne di larghezza fissa: codice stazione, codice variabile, data e ora, valore, flag);
- il file `MASE_L1_GRAN_*.csv`, con l'elenco delle grandezze (codice e nome delle variabili);
- il file `MASE_L1_SITI_*.csv`, con i dati delle stazioni (latitudine, longitudine, altitudine, provincia).

## 4. Importare i dati grezzi (una tantum)

```python
ams.setup_data()                      # importa solo gli anni che non hanno ancora il .nc
ams.setup_data(anni=[2024, 2025])     # rifà solo gli anni indicati (es. l'anno in corso)
ams.setup_data(sovrascrivi=True)      # rifà tutti gli anni da zero
```

Ogni anno richiede circa 3 minuti. Il risultato è un file `meteo_<anno>.nc` nella cartella `dati`.

Quando usare le tre forme:

- **Prima volta**: `ams.setup_data()`.
- **Nuovi dati dell'anno in corso**: `ams.setup_data(anni=[2026])`. Gli anni indicati si rifanno sempre.
- **Dopo aver cambiato il codice di import**: `ams.setup_data(sovrascrivi=True)`.

Per un solo anno puoi usare `ams.importa_anno(2024)`.

### Cosa fa l'import, passo per passo

1. Legge i metadati (`GRAN` e `SITI`) e tiene solo le variabili del catalogo della libreria.
2. Legge tutti i file `*.txt` dell'anno.
3. **Sposta il tempo di un'ora indietro.** In ARSIAL il timestamp è la *fine* dell'ora. Nel cubo il timestamp è l'**inizio** dell'ora: il valore delle 14:00 è quello dell'intervallo 14:00–15:00. L'ora è in UTC.
4. **Controlla i flag.** Il flag `00` significa dato buono. Gli altri (`99`) significano dato assente. Il programma verifica che dove il flag non è `00` la misura sia davvero vuota e lo scrive a video. Se trova dati con flag 99 ti avvisa.
5. **Mette a 0 le ore notturne** di radiazione ed eliofania. Di notte il sole non c'è: lo zero è fisica, non una stima. Il numero di ore riempite viene stampato.
6. **Calcola l'ETo FAO56** oraria (evapotraspirazione di riferimento) e la aggiunge come ultima variabile.
7. Scrive il file `.nc`, con gli attributi `stamp="start"` e `notte="zero"`.

La ETo è l'unica variabile **calcolata**. Tutte le altre sono misurate.

## 5. Caricare il cubo

```python
cubo = ams.carica_cubo()                    # tutti gli anni presenti
cubo = ams.carica_cubo(anni=[2024, 2025])   # solo alcuni anni
```

Gli anni presenti si possono vedere con `ams.anni_disponibili()`.

Se un `.nc` è stato fatto con una versione vecchia del codice (tempo a fine ora, senza zeri notturni, variabili diverse), `carica_cubo` si ferma e dice quale anno rifare:

```text
ValueError: meteo_2018.nc ... rifallo con ams.importa_anno(2018)
```

Caricare tutti gli anni occupa circa 3 GB di memoria (227.928 ore × 25 variabili × 127 stazioni × 4 byte). Se non serve tutto, carica solo gli anni necessari.

## 6. Cosa c'è nel cubo

Il cubo è un oggetto `Cubo`. Si stampa così:

```python
cubo
# Cubo(T=227928, V=25, S=127)
```

- **T** = numero di ore (asse del tempo, una riga per ora, senza salti),
- **V** = numero di variabili (24 misurate + ETo),
- **S** = numero di stazioni.

| Attributo | Forma | Cosa è |
|---|---|---|
| `cubo.dati` | `(T, V, S)` | I valori. Tipo `float32`. **Il dato mancante è `NaN`.** |
| `cubo.tempi` | `(T,)` | Date e ore (`datetime64`), orarie e regolari, inizio ora, UTC. |
| `cubo.variabili` | lista di `V` nomi | I nomi ufficiali ARSIAL delle variabili. |
| `cubo.cod_stazione` | `(S,)` | I codici delle stazioni (es. 38, 39, 40...). |
| `cubo.meta['lat']`, `['lon']`, `['alt']` | `(S,)` | Latitudine, longitudine, altitudine di ogni stazione. |
| `cubo.attributi['provincia']` | `(S,)` | Provincia di ogni stazione. |
| `cubo.attributi['anni']` | lista | Anni caricati. |

Controllo rapido delle dimensioni:

```python
cubo.dati.shape            # (T, V, S)
cubo.tempi.shape           # (T,)
cubo.variabili             # elenco dei nomi
cubo.cod_stazione.shape    # (S,)
cubo.meta['lat'].shape     # (S,)
```

### I codici stazione non sono posizioni

`cubo.cod_stazione[0]` è il codice della prima stazione (nel nostro caso 38). Il codice 38 non è la posizione 38.
Per passare dal codice alla posizione si usa:

```python
cubo.cod_stazione[0]          # 38: codice della stazione in posizione 0
cubo.indice_stazione(38)      # array([0]): la stazione 38 è in posizione 0
```

Allo stesso modo per le variabili: `cubo.indice_variabile("Precipitazione oraria")`.

**Regola d'uso: si lavora sempre per nome** (codice stazione, nome variabile). Gli indici numerici servono solo dentro la libreria.

## 7. Esplorare il cubo

### 7.1 Dove sono le stazioni

```python
cubo.mappa_stazioni()
```

Disegna il Lazio con le stazioni e il loro codice. Con `etichette=False` toglie i codici.

### 7.2 Estrarre una variabile

```python
stazioni = [38, 39, 40]
temp = cubo.estrai("Temperatura media oraria a 2 m",
                   stazioni=stazioni,
                   inizio="2024-03-01", fine="2024-04-01")     # fine esclusa
temp.shape      # (ore, stazioni)
```

Il risultato è un array NumPy con le ore sulle righe e le stazioni sulle colonne. Se `stazioni` non è indicato, prende tutte. Se `inizio` e `fine` non sono indicati, prende tutto il periodo.

### 7.3 Più variabili insieme

`estrai` fa una variabile alla volta. Per più variabili si convertono i nomi in indici:

```python
import numpy as np

variabili = ["Temperatura media oraria a 2 m",
             "Precipitazione oraria",
             "Umidità relativa aria a 2 m media oraria"]

ti = (cubo.tempi >= np.datetime64("2024-03-01")) & (cubo.tempi < np.datetime64("2024-04-01"))
vi = [cubo.indice_variabile(v) for v in variabili]
si = cubo.indice_stazione(stazioni)

x = cubo.dati[np.ix_(ti, vi, si)]      # forma (ore, 3 variabili, 3 stazioni)
```

### 7.4 Una serie sola, anche come tabella

```python
import pandas as pd

pioggia_39 = x[:, 1, 1]                # variabile 1 (Precipitazione), stazione 39 (seconda della lista)
tempi = cubo.tempi[ti]

df = pd.DataFrame(x[:, :, 0], index=tempi, columns=variabili)    # stazione 38
df.describe()
```

### 7.5 Profilo mensile di una variabile

```python
v = "Temperatura media oraria a 2 m"

cubo.profilo_mensile(v, stazioni=38)                      # una stazione: una linea per anno
cubo.profilo_mensile(v, stazioni=[38, 39, 40])            # poche stazioni: unite insieme (pooled)
cubo.profilo_mensile(v, stazioni=[38, 39], unisci_stazioni=False)   # una figura per stazione
cubo.profilo_mensile(v)                                   # tutte le stazioni: mediana e percentili
cubo.profilo_mensile(v, evidenzia_anni=[2025])            # evidenzia un anno sopra le bande
```

Come si legge il grafico:

- con **almeno 5 valori per mese** (anni × stazioni): la mediana è la linea grigia spessa; la banda grigia è il 25–75° percentile; la banda chiara è il 10–90°;
- con **meno di 5 valori**: una linea per ogni anno;
- un mese vale solo se ha almeno l'80% di ore con dato (`frac_min=0.8`);
- media o somma si scelgono in automatico dal catalogo (temperatura = media; precipitazione = somma).

Il titolo dice cosa è stato unito, ad esempio `5 stazioni unite, anno 2024, n per mese: 5-5`.

### 7.6 Disponibilità dei dati

```python
fig, per_stazione = cubo.mappa_disponibilita(ultimi_anni=5)
```

Mappa delle stazioni con:

- **colore** = anni di serie, dal primo all'ultimo dato: ≤5 rosso, 6–10 arancione, 11–15 giallo, 16–20 verde chiaro, >20 verde scuro;
- **forma** = variabili misurate:
  - cerchio: la base (temperatura media, minima e massima, precipitazione, umidità dell'aria);
  - quadrato: base + radiazione totale;
  - diamante: base + radiazione totale + eliofania + PAR;
- **x nera sottile** sul marker: stazione dismessa, cioè senza nessun dato negli ultimi 5 anni.

Stampa anche la classifica delle variabili, dalla più monitorata alla meno monitorata (ultimi 5 anni, ETo esclusa). Ritorna la figura e una tabella con anni di serie, set e stato di dismissione di ogni stazione.

Per l'elenco delle stazioni dismesse:

```python
per_stazione.index[per_stazione.dismessa]
```

### 7.7 Il catalogo delle variabili

```python
ams.VARIABILI_CUBO                  # elenco dei nomi
ams.leggi_specifica("Precipitazione oraria")
# SpecVariabile(nome='Precipitazione oraria', unita='mm', aggregazione='somma')
ams.variabili_senza_specifica()     # variabili senza unità e regola di aggregazione (direzioni vento, livelli diga...)
```

La regola di aggregazione dice come si passa da ora a giorno o mese: `somma` (precipitazione, radiazione, ETo), `media` (temperatura media, umidità, vento), `max`, `min`.
Per le variabili senza regola la libreria dà errore: meglio fermarsi che aggregare nel modo sbagliato.

## 8. Aggregare i dati

```python
periodi, valori, frac_valida = ams.aggrega(cubo, "Precipitazione oraria", frequenza="M")
```

`frequenza` può essere `"D"` (giornaliera) o `"M"` (mensile). `valori` ha una riga per periodo e una colonna per stazione; è `NaN` dove i dati non bastano. `frac_valida` è la frazione di ore con dato.

L'aggregazione usa la regola del catalogo. Prima di aggregare, la libreria scarta i giorni con troppi buchi:

- **medie, massimi, minimi**: il giorno vale se ognuna delle quattro fasce da 6 ore (0–5, 6–11, 12–17, 18–23) ha almeno un dato;
- **somme** (precipitazione, radiazione, ETo): il giorno vale se ha almeno 20 ore con dato.

Un periodo (mese) vale se ha almeno l'80% di giorni validi (`frac_min=0.8`).
Per disattivare il controllo giornaliero: `copertura=False`.

I dettagli sono in `docs/html/qualita-strumenti.html`.

## 9. Problemi frequenti

| Messaggio o problema | Cosa fare |
|---|---|
| `Percorso grezzi non impostato` | Esegui `ams.imposta_percorsi(grezzi=...)`. |
| `Cartella grezzi non trovata` | Controlla che dentro la cartella `grezzi` ci siano le sottocartelle `2000/`, `2001/`... |
| `Cubo mancante: .../meteo_2024.nc` | Esegui `ams.importa_anno(2024)` (o `ams.setup_data()`). |
| `... rifallo con ams.importa_anno(...)` | Il `.nc` è vecchio. Rifai gli anni: `ams.setup_data(sovrascrivi=True)`. |
| `Variabile '...' assente nel cubo` | Il nome deve essere uguale a quello ufficiale: copia da `cubo.variabili`. |
| `Stazione ... assente nel cubo` | Usa il codice stazione (vedi `cubo.cod_stazione`), non la posizione. |
| `ATTENZIONE ... record con flag 99 MA con dato` | Durante l'import: alcuni dati hanno il flag di assente ma un valore. Segnalalo: va controllato. |

## 10. Riassunto: i comandi essenziali

```python
import agrometscan as ams

# una volta sola
ams.imposta_percorsi(grezzi="/percorso/grezzi", dati="/percorso/nc",
                     esterni="/percorso/esterni", analisi="/percorso/analisi")   # questi due sono facoltativi
ams.setup_data()

# ogni volta che si lavora
cubo = ams.carica_cubo()
cubo.mappa_stazioni()
cubo.mappa_disponibilita()
cubo.profilo_mensile("Temperatura media oraria a 2 m", stazioni=38)
t = cubo.estrai("Temperatura media oraria a 2 m", stazioni=[38, 39], inizio="2024-01-01", fine="2025-01-01")
```
