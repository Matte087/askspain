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

# --- Parametri di chunking e retrieval ---
CHUNK_MAX_CHARS = 1500  # dimensione "morbida" massima di un chunk, in caratteri
N_RESULTS = 8            # numero di chunk recuperati per ogni domanda

# --- API key ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
