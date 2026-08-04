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

# --- Modelli (override possibile da .env, vedi .env.example) ---
VOYAGE_MODEL = os.getenv("VOYAGE_MODEL", "voyage-multilingual-2")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")

# --- Parametri di chunking e retrieval ---
CHUNK_MAX_CHARS = 1500  # dimensione "morbida" massima di un chunk, in caratteri
N_RESULTS = 5            # numero di chunk recuperati per ogni domanda

# --- API keys ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")
