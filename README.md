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
  embedding (OpenAI text-embedding-3-small)
        │
        ▼
  ChromaDB (chroma_db/)  ◄── persistente su disco


                    QUERY (ad ogni domanda)
"come faccio il NIE?"
        │
        ▼
  classificazione categoria      query.py + retrieval.py
  (instrada verso nie/empadronamiento/
   fiscalita_autonomo/sanita, o nessuna
   se ambigua — nessun filtro in quel caso)
        │
        ▼
  ricerca ibrida: vettoriale (OpenAI)
  + keyword (BM25), fuse con
  Reciprocal Rank Fusion
        │
        ▼
  reranking con cross-encoder locale
  multilingue (mmarco-mMiniLMv2)
        │
        ▼
  prompt a gpt-4o-mini con SOLO
  i chunk selezionati come contesto
        │
        ▼
  risposta con citazioni inline come
  link Markdown alla fonte ufficiale +
  elenco fonti usate
```

Punti chiave:

- **Chunking semantico**: i documenti Markdown vengono divisi per sezione (usando le
  intestazioni `#`/`##`/...) e, se necessario, ulteriormente per paragrafo — mai a
  caratteri fissi, per preservare il significato di ogni chunk.
- **Metadata su ogni chunk**: `categoria`, `fonte` (nome del file originale),
  `data_ingestion` e `fonti_ufficiali` (le URL della sezione "Fonti ufficiali" del
  documento, estratte da `ingest.py`), per poter sempre risalire all'origine di
  ogni informazione.
- **No allucinazioni per design**: il prompt di sistema istruisce il modello a
  rispondere solo sulla base dei chunk recuperati e a dichiarare esplicitamente
  quando l'informazione non è sufficiente, invece di completarla con conoscenza
  generale.
- **Fonti sempre citate con link cliccabili**: il modello cita ogni affermazione
  con un link Markdown `[testo descrittivo](URL)` alla fonte ufficiale reale
  (es. `[Formulario EX-15](https://...)`), non un'etichetta generica tipo
  "Documento N" — usa sempre l'URL esatta fornita nel contesto, mai una inventata.
  Se un documento non ha nessuna URL disponibile, la fonte viene comunque citata a
  parole. L'elenco delle fonti usate viene inoltre stampato in fondo alla risposta.
- **Retrieval ibrido e filtrato** (Fase 2): la domanda viene prima instradata
  verso la categoria più pertinente, se riconoscibile; la ricerca combina poi
  similarità vettoriale e keyword matching (BM25) via Reciprocal Rank Fusion,
  e un cross-encoder locale multilingue riordina i candidati prima di
  passarli al modello — vedi `retrieval.py`.

## Stack tecnico

| Componente         | Scelta                          | Perché |
|---------------------|----------------------------------|--------|
| Linguaggio          | Python 3.11+                    | Standard per l'AI engineering |
| LLM                 | OpenAI API (`gpt-4o-mini`)      | Generazione della risposta finale, buon rapporto qualità/costo |
| Embeddings          | OpenAI (`text-embedding-3-small`) | Stesso provider del LLM, un solo servizio/chiave da gestire per l'intero progetto |
| Vector database     | ChromaDB (locale, persistente)  | Semplice da eseguire in locale, nessuna infrastruttura esterna richiesta per l'MVP |
| Ricerca keyword     | BM25 (`rank-bm25`)              | Ricerca ibrida: cattura termini esatti (NIE, TIE, Modelo 130) che l'embedding può diluire |
| Reranking           | Cross-encoder locale multilingue (`mmarco-mMiniLMv2-L12-H384-v1`) | Valuta (domanda, chunk) congiuntamente per un pool ristretto di candidati; la variante multilingue è necessaria per query in italiano su documenti italiano/spagnolo |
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

Poi apri `.env` e inserisci la tua chiave:

- `OPENAI_API_KEY` — da [platform.openai.com/api-keys](https://platform.openai.com/api-keys)
  (usata sia per gli embedding sia per la generazione della risposta)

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

Da riga di comando, in due modalità:

```bash
# Domanda singola, senza storico di conversazione
python query.py "come faccio il NIE?"

# Modalità conversazionale interattiva, con memoria tra le domande
python query.py
```

Il sistema stampa la risposta del modello (con citazioni inline come link Markdown
alle fonti ufficiali, es. `[Formulario EX-15](https://...)`), la categoria rilevata
e l'elenco delle fonti usate.

Oppure tramite l'interfaccia web:

```bash
streamlit run app.py
```

apre una chat nel browser (`http://localhost:8501`) con la stessa pipeline e
la stessa memoria di conversazione della modalità interattiva da riga di
comando — entrambe richiamano la logica condivisa in `engine.py`.

## Limitazioni note

Il retrieval ibrido con filtro categoria e reranking (Fase 2) e la
conversazione multi-turno con interfaccia web (Fase 3) sono implementati.
Non include ancora: aggiornamento automatico delle fonti, o un sistema di
valutazione (eval) delle risposte — previsti nelle fasi successive del
progetto (vedi `SKILLS_ROADMAP.md`).

Il reranking con cross-encoder locale (`sentence-transformers` + PyTorch,
~1-2 GB di dipendenze) può essere disattivato impostando `RERANK_ENABLED=false`
in `.env`: utile come fallback in ambienti con RAM limitata (es. un piano
di hosting gratuito), dove caricare il modello rischia un
out-of-memory. Con il reranking disattivato il retrieval si ferma alla
ricerca ibrida (vettoriale + keyword, fuse con Reciprocal Rank Fusion), più
leggera ma meno precisa.
