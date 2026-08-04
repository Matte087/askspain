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

- [ ] Setup ambiente Python (venv, requirements.txt)
- [ ] Struttura repo (data/, ingest.py, query.py, README.md)
- [ ] 4 categorie di contenuto iniziali, definitive per l'MVP:
      1. NIE (richiesta, rinnovo, cita previa)
      2. Empadronamiento (iscrizione anagrafica comunale)
      3. Fiscalità per autónomo (regime fiscale, IRPF, differenze con l'Italia)
      4. Sanità (Tarjeta Sanitaria, Convenio Especial)
- [ ] Chunking dei documenti (per paragrafo/sezione, non a caratteri fissi)
- [ ] Metadata per ogni chunk (categoria, fonte, data)
- [ ] Generazione embedding (Anthropic o Voyage embeddings)
- [ ] Vector database (Chroma in locale, o pgvector su Supabase)
- [ ] Script di query: ricerca top-k chunk + generazione risposta con Claude API
- [ ] Gestione caso "non lo so" (se non trova info pertinenti, non deve inventare)
- [ ] README con spiegazione architettura + istruzioni d'uso

## FASE 2 — Retrieval avanzato

- [ ] Ricerca ibrida (vettoriale + keyword, utile per termini esatti tipo "NIE", "TIE")
- [ ] Filtro per categoria/metadata (non cercare in sanità se la domanda è su banca)
- [ ] Reranking dei risultati (cross-encoder o simile, per migliorare precisione)
- [ ] Citazione delle fonti nella risposta finale

## FASE 3 — Conversazione e interfaccia

- [ ] Gestione conversazione multi-turno (memoria di contesto tra domande)
- [ ] Interfaccia web semplice (Streamlit o Gradio)
- [ ] (opzionale) Deploy pubblico con link demo live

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
Python · Claude API · Vector Database (Chroma/pgvector) · Embeddings ·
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
