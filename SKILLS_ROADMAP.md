# RAG Expat Assistant — Skills Roadmap

Questo file è la mappa di riferimento del progetto. Contiene TUTTE le skill/funzionalità
tecniche da implementare, organizzate per fase. Serve come contesto persistente per
Claude Code: ogni volta che si lavora al progetto, si può partire da qui per sapere
cosa è già stato fatto e cosa manca.

Obiettivo del progetto: dimostrare competenze AI Engineering richieste dal mercato 2026
(RAG, agenti, MLOps leggero, data pipeline, evals) attraverso un caso d'uso reale
(assistente per italiani che si trasferiscono in Spagna), collegato a MiSalto.

Obiettivo doppio del progetto:
1. Showcase visibile: essere iper-precisi e sempre aggiornati sulle 4 categorie scelte
   (contenuto verificato, no allucinazioni, aggiornamento automatico mensile)
2. Vero prodotto dimostrato: la solidità ingegneristica dietro (RAG + agenti + evals),
   che è ciò che effettivamente vende le skill su LinkedIn — le 4 categorie sono
   il caso d'uso concreto che rende visibile e testabile quell'ingegneria

Marcare con [x] quando una skill è implementata e funzionante.

---

## FASE 1 — MVP RAG di base

- [x] Setup ambiente Python (venv, requirements.txt)
- [x] Struttura repo (data/, ingest.py, query.py, README.md)
- [x] 4 categorie di contenuto iniziali, definitive per l'MVP:
      - [x] NIE (richiesta, rinnovo, cita previa)
      - [x] Empadronamiento (iscrizione anagrafica comunale)
      - [x] Fiscalità per autónomo (regime fiscale, IRPF, differenze con l'Italia)
      - [x] Sanità (Tarjeta Sanitaria, Convenio Especial)
- [x] Chunking dei documenti (per paragrafo/sezione, non a caratteri fissi)
- [x] Metadata per ogni chunk (categoria, fonte, data)
- [x] Generazione embedding (OpenAI `text-embedding-3-small`)
- [x] Vector database (Chroma in locale)
- [x] Script di query: ricerca top-k chunk + generazione risposta con OpenAI API (`gpt-4o-mini`)
- [x] Gestione caso "non lo so" (se non trova info pertinenti, non deve inventare)
- [x] README con spiegazione architettura + istruzioni d'uso

- [x] Ricerca ibrida (vettoriale + keyword, utile per termini esatti tipo "NIE", "TIE")
- [x] Filtro per categoria/metadata (non cercare in sanità se la domanda è su banca)
- [x] Reranking dei risultati (cross-encoder o simile, per migliorare precisione)
- [x] Citazione delle fonti nella risposta finale

**Caso reale che ha motivato questa fase, e come è stato risolto** (aperto
il 2026-08-05, risolto lo stesso giorno): la query "non lavoro e vivo in
Spagna, quanto costa il convenio especial...?" falliva perché il chunk con
l'importo esatto (in `sanita/convenio-especial-asistencia-sanitaria.md`) si
posizionava oltre il top-8 nel retrieval puramente vettoriale, surclassato
da più chunk del documento più generico `sistema-sanitario-e-diritti-accesso.md`
sullo stesso argomento. Un primo fix nel chunking (`ingest.py` —
`extract_doc_title`, titolo H1 del documento aggiunto a ogni chunk) aveva
migliorato il ranking da 16° a 12°, non a sufficienza. Implementando la
Fase 2 (`retrieval.py`) il caso si è risolto — con una sorpresa: il primo
cross-encoder scelto (`ms-marco-MiniLM-L-6-v2`, inglese) *peggiorava* le
cose, penalizzando con punteggi negativi anche i chunk italiani corretti
(il chunk giusto passava dal 14° al 15° posto dopo il reranking). Causa:
è addestrato solo su testo inglese, quindi fuori dominio su query/documenti
in italiano. Sostituendolo con `mmarco-mMiniLMv2-L12-H384-v1` (la sua
variante multilingue, stesso task ma addestrata anche su italiano e
spagnolo) il chunk corretto è salito al 3° posto e la query ora risponde
correttamente. **Lezione**: un cross-encoder monolingua su un corpus
multilingue non è solo "meno efficace", può essere attivamente dannoso —
verificare sempre la lingua di addestramento del modello di reranking
rispetto al proprio corpus, non solo la sua reputazione generale.

## FASE 3 — Conversazione e interfaccia

- [x] Gestione conversazione multi-turno (memoria di contesto tra domande)
- [x] Interfaccia web semplice (Streamlit o Gradio)
- [ ] (opzionale) Deploy pubblico con link demo live

**Nota in preparazione al deploy**: aggiunto `RERANK_ENABLED` (env var,
default `true`) per disattivare il cross-encoder locale senza toccare il
codice, come fallback se il piano gratuito della piattaforma di hosting va
in out-of-memory per via di `sentence-transformers`/PyTorch (~1-2 GB). In
quel caso il retrieval si ferma alla ricerca ibrida fusa con RRF, senza
reranking — verificato che i risultati restino comunque grounded e
corretti, solo potenzialmente meno precisi sui casi limite.

**Implementazione**: nuovo modulo `engine.py` che incapsula l'intera
pipeline (riformulazione della domanda con `condense_question` per
risolvere i riferimenti impliciti nei follow-up, poi la stessa pipeline
Fase 2), condiviso tra `query.py` (ora con una modalità interattiva REPL,
oltre alla domanda singola) e `app.py` (interfaccia di chat Streamlit).
Testato con una domanda di follow-up ("e per i pensionati?" dopo una
domanda sulla sanità) che ha correttamente mantenuto il contesto, e con
Playwright per verificare l'interfaccia web end-to-end in un browser reale
(nessun errore console, risposta e citazioni renderizzate correttamente).

## FASE 4 — Agente di aggiornamento automatico

- [ ] Script di scraping delle fonti ufficiali (pagine gov.es, exteriores.gob.es, ecc.)
- [ ] Confronto automatico vecchio vs nuovo contenuto (diff testuale o Claude come giudice)
- [ ] Re-ingestion automatica dei documenti cambiati (nuovo chunking + embedding + sostituzione nel DB)
- [ ] Notifica (email/Slack) quando viene rilevato un cambiamento, prima di andare live
- [ ] Automazione schedulata (GitHub Actions o n8n, cadenza mensile)

## FASE 5 — Qualità ed evals (skill "MLOps/observability")

- [ ] Set di domande di test con risposte attese per ogni categoria
- [ ] Metrica di retrieval (recall@k — quanto spesso trova il chunk giusto)
- [ ] Log delle domande reali fatte al sistema (per capire dove fallisce)
- [ ] Dashboard semplice con metriche d'uso (numero domande, costi API stimati, tempo di risposta)

## FASE 6 — Espansione contenuti (crescita settimanale)

- [ ] Aggiungere nuove categorie una alla volta (lavoro, casa, banca, famiglia, vita quotidiana...)
- [ ] Verificare/aggiornare fonti esistenti
- [ ] Alternare: una settimana contenuti, una settimana funzionalità tecnica nuova
      (così il progetto cresce sia in dati che in complessità, utile per la vetrina)

---

## Testo per LinkedIn (sezione In primo piano)

**Titolo:**
AskSpain — Assistente AI per italiani che si trasferiscono in Spagna

**Descrizione:**
Sistema RAG (Retrieval-Augmented Generation) che risponde a domande su burocrazia e vita
in Spagna (NIE, empadronamiento, fiscalità, sanità) basandosi solo su fonti verificate,
evitando risposte inventate. Include un agente AI che controlla mensilmente eventuali
aggiornamenti normativi e aggiorna automaticamente la base di conoscenza.

**Stack tecnico:**
Python · OpenAI API (gpt-4o-mini) · Vector Database (Chroma/pgvector) · Embeddings ·
Hybrid Search & Reranking · Automazione con GitHub Actions/n8n

**Skill dimostrate (sintesi):**
RAG, Vector Databases, Embeddings, Hybrid Search & Reranking, AI Agents,
Prompt Engineering, LLM API Integration, Data Pipeline/Web Scraping,
MLOps/Evals & Observability, Python, Deployment, Workflow Automation

**Nota:** quando il progetto è più maturo, aggiungere un numero concreto alla descrizione
(es. numero di documenti coperti, tempo medio di risposta) per aumentare la credibilità.

---

## Note architetturali da rispettare fin dall'inizio

- Ogni chunk deve avere metadata di categoria fin dalla Fase 1, anche con sole 4 categorie —
  evita di dover rifare tutto quando si scala a più categorie in Fase 6
- Le fonti vanno tracciate (URL/documento di origine) fin dall'inizio, per poter
  implementare la citazione fonti in Fase 2 senza doverle recuperare a posteriori
- Il progetto è pensato per poter essere "spostato" dentro MiSalto in futuro,
  quindi evitare dipendenze troppo legate a un ambiente demo usa-e-getta
