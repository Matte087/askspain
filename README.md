# AskSpain

**AskSpain** è un sistema RAG (Retrieval-Augmented Generation) che risponde a domande
sulle procedure burocratiche per italiani che si trasferiscono in Spagna — NIE,
empadronamiento, fiscalità per autónomo e sanità — basandosi **esclusivamente** su
documenti verificati forniti in fase di ingestion, senza inventare informazioni.

Questo è un progetto portfolio pensato per dimostrare, in modo concreto e verificabile,
competenze di AI Engineering: gestione di una pipeline RAG completa (chunking,
embedding, vector database, retrieval, generazione), attenzione al controllo delle
allucinazioni e tracciabilità delle fonti. La Fase 1 (questo MVP) copre solo 4
categorie, ma l'architettura è pensata per scalare a più categorie e più
funzionalità (ricerca ibrida, reranking, interfaccia web, aggiornamento automatico
delle fonti) senza dover essere riscritta da zero.

## Architettura

Il sistema è diviso in due fasi indipendenti, entrambe eseguibili da riga di comando:

```
                    INGESTION (una tantum / quando cambiano i documenti)
data/<categoria>/*.md
        │
        ▼
  chunking semantico            ingest.py
  (per sezione/paragrafo)
        │
        ▼
  embedding (Voyage AI)
        │
        ▼
  ChromaDB (chroma_db/)  ◄── persistente su disco


                    QUERY (ad ogni domanda)
"come faccio il NIE?"
        │
        ▼
  embedding della domanda        query.py
        │
        ▼
  ricerca dei chunk più simili
  in ChromaDB (top 5)
        │
        ▼
  prompt a Claude con SOLO
  i chunk recuperati come contesto
        │
        ▼
  risposta + elenco delle fonti usate
```

Punti chiave:

- **Chunking semantico**: i documenti Markdown vengono divisi per sezione (usando le
  intestazioni `#`/`##`/...) e, se necessario, ulteriormente per paragrafo — mai a
  caratteri fissi, per preservare il significato di ogni chunk.
- **Metadata su ogni chunk**: `categoria`, `fonte` (nome del file originale) e
  `data_ingestion`, per poter sempre risalire all'origine di ogni informazione.
- **No allucinazioni per design**: il prompt di sistema istruisce Claude a rispondere
  solo sulla base dei chunk recuperati e a dichiarare esplicitamente quando
  l'informazione non è sufficiente, invece di completarla con conoscenza generale.
- **Fonti sempre citate**: ogni risposta è accompagnata dall'elenco dei documenti
  effettivamente usati per generarla.

## Stack tecnico

| Componente         | Scelta                          | Perché |
|---------------------|----------------------------------|--------|
| Linguaggio          | Python 3.11+                    | Standard per l'AI engineering |
| LLM                 | Claude API (`anthropic`)        | Generazione della risposta finale |
| Embeddings          | Voyage AI (`voyage-multilingual-2`) | Partner ufficiale raccomandato da Anthropic per RAG; buona qualità su contenuti multilingua (italiano/spagnolo) |
| Vector database     | ChromaDB (locale, persistente)  | Semplice da eseguire in locale, nessuna infrastruttura esterna richiesta per l'MVP |
| Gestione secrets    | `python-dotenv` + `.env`        | Le chiavi API non finiscono mai nel codice o nel repo |

## Setup ed esecuzione in locale

### 1. Clona il repo e crea un ambiente virtuale

```bash
git clone <url-del-repo> askspain
cd askspain
python3 -m venv .venv
source .venv/bin/activate   # su Windows: .venv\Scripts\activate
```

### 2. Installa le dipendenze

```bash
pip install -r requirements.txt
```

### 3. Configura le API key

```bash
cp .env.example .env
```

Poi apri `.env` e inserisci le tue chiavi:

- `ANTHROPIC_API_KEY` — da [console.anthropic.com](https://console.anthropic.com/)
- `VOYAGE_API_KEY` — da [dashboard.voyageai.com](https://dashboard.voyageai.com/)
  (Voyage AI offre un piano gratuito sufficiente per progetti di questa scala)

### 4. Aggiungi i documenti sorgente

Inserisci i tuoi file Markdown (`.md`) verificati dentro le rispettive cartelle:

```
data/nie/
data/empadronamiento/
data/fiscalita_autonomo/
data/sanita/
```

Ogni file dovrebbe usare intestazioni Markdown (`#`, `##`) per separare le sezioni:
il chunking si basa su queste per costruire chunk semanticamente coerenti.

### 5. Esegui l'ingestion

```bash
python ingest.py
```

Legge tutti i documenti in `data/`, li divide in chunk, genera gli embedding e li
salva in `chroma_db/` (creata automaticamente). Da rilanciare ogni volta che i
documenti in `data/` cambiano — ogni esecuzione ricostruisce l'indice da zero,
così resta sempre allineato ai file presenti.

### 6. Fai una domanda

```bash
python query.py "come faccio il NIE?"
```

Il sistema stampa la risposta di Claude, basata solo sui documenti recuperati,
seguita dall'elenco delle fonti usate.

## Limitazioni note (Fase 1)

Questo è deliberatamente un MVP. Non include ancora: ricerca ibrida/reranking,
interfaccia web, aggiornamento automatico delle fonti, o un sistema di valutazione
(eval) delle risposte — tutte previste in fasi successive del progetto.
