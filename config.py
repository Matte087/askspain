"""
config.py — configurazione condivisa tra ingest.py e query.py.

Centralizzare qui percorsi, categorie e nomi dei modelli rende il progetto
più facile da far crescere: aggiungere una nuova categoria o cambiare
modello richiede una modifica in un solo punto, non in entrambi gli script.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Percorsi ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "askspain"

# --- Categorie coperte (Fase 1) ---
# Per aggiungere una categoria in futuro: creare data/<nome>/ e aggiungerla qui.
CATEGORIES = [
    "nie",
    "empadronamiento",
    "fiscalita_autonomo",
    "sanita",
]

# --- Modelli OpenAI (override possibile da .env, vedi .env.example) ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")

# --- Modello di reranking (Fase 2) ---
# Cross-encoder locale, leggero e adatto a girare su CPU: valuta la coppia
# (domanda, chunk) invece di confrontare due embedding indipendenti, quindi
# è più preciso della sola ricerca vettoriale ma troppo lento per essere
# usato su tutta la collection — si applica solo al pool di candidati
# prodotto dalla ricerca ibrida.
#
# NOTA: il modello "ms-marco-MiniLM" (la scelta più comune per il reranking
# in inglese) è stato scartato dopo un test concreto: addestrato solo su
# testo inglese, penalizzava sistematicamente i chunk italiani corretti
# (punteggi negativi anche per contenuto pertinente). "mmarco-mMiniLMv2" è
# la sua controparte multilingue, addestrata sullo stesso task (mMARCO) ma
# su più lingue incluse italiano e spagnolo — necessaria qui perché le
# domande sono in italiano e i documenti mescolano termini italiani e
# spagnoli (NIE, empadronamiento, autónomo...).
CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)

# Reranking disattivabile via env var: utile come fallback se il
# cross-encoder locale (sentence-transformers + PyTorch, ~1-2 GB installati)
# causa problemi di memoria in ambienti con RAM limitata (es. il piano
# gratuito di una piattaforma di hosting). Se disattivato, il retrieval si
# ferma alla fusione RRF (vettoriale + keyword): più leggero e veloce, ma
# meno preciso. Va deciso in anticipo, non rilevato automaticamente: un
# processo terminato per out-of-memory viene ucciso dal sistema operativo,
# non sollevato come eccezione Python catturabile con un try/except.
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").strip().lower() not in (
    "false",
    "0",
    "no",
)

# --- Parametri di chunking e retrieval ---
CHUNK_MAX_CHARS = 1500     # dimensione "morbida" massima di un chunk, in caratteri
CANDIDATE_POOL_SIZE = 20   # candidati recuperati da vettoriale+keyword prima del reranking
N_RESULTS = 5              # chunk finali, dopo il reranking, passati al modello
RRF_K = 60                 # costante standard per la Reciprocal Rank Fusion

# --- API key ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Codice di sblocco "pro" (opzionale): se impostato, l'interfaccia web
# (app.py) mostra un campo per inserirlo e, se corretto, bypassa
# MAX_QUESTIONS_PER_SESSION solo per quella sessione — non un vero sistema
# di autenticazione, solo un modo per l'autore di usare la demo pubblica
# senza il limite pensato per gli utenti anonimi. None (nessuna variabile
# impostata) disattiva lo sblocco: il campo resta visibile ma non sblocca
# mai nulla, così il comportamento di default per un deploy senza questo
# secret configurato resta quello di prima.
PRO_ACCESS_CODE = os.getenv("PRO_ACCESS_CODE") or None
