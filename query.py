"""
query.py — interrogazione del sistema RAG da linea di comando.

Flusso (Fase 2 — retrieval avanzato, vedi retrieval.py):
    1. Prende una domanda da linea di comando
    2. Classifica la domanda in una categoria (se riconoscibile), per
       filtrare il rumore nel retrieval
    3. Ricerca ibrida: vettoriale (OpenAI text-embedding-3-small) + keyword
       (BM25), fuse con Reciprocal Rank Fusion
    4. Reranking dei candidati con un cross-encoder locale
    5. Chiede al modello (gpt-4o-mini) di rispondere SOLO sulla base dei
       chunk selezionati, citando la fonte usata per ogni affermazione
    6. Stampa la risposta e, sotto, le fonti usate

Uso:
    python query.py "come faccio il NIE?"
"""

import sys

import chromadb
from openai import OpenAI

import config
import retrieval


# Regole esplicite anti-allucinazione: il vincolo più importante dell'intero
# sistema. Il modello deve rispondere solo dal contesto recuperato e
# dichiarare apertamente quando l'informazione manca. Richiediamo inoltre
# una citazione inline per ogni affermazione, non solo l'elenco fonti finale:
# rende più facile per l'utente verificare da dove viene ogni singola frase.
SYSTEM_PROMPT = """Sei l'assistente di AskSpain, un sistema che aiuta italiani \
trasferiti in Spagna con procedure burocratiche (NIE, empadronamiento, fiscalità \
per autónomo, sanità).

Regole tassative:
- Rispondi SOLO usando le informazioni contenute nei documenti forniti nel contesto.
- Non inventare mai procedure, numeri, requisiti o scadenze non presenti nel contesto.
- Se il contesto non contiene informazioni sufficienti per rispondere (anche solo in \
parte), dillo esplicitamente invece di provare a colmare le lacune con conoscenza generale.
- Dopo ogni affermazione tratta dal contesto, cita tra parentesi quadre il documento da \
cui proviene, nel formato [Documento N], usando la numerazione indicata nel contesto.
- Rispondi in italiano, in modo chiaro e diretto.
"""


def embed_question(question, openai_client):
    """Genera l'embedding della domanda con lo stesso modello usato in ingestion."""
    response = openai_client.embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=[question],
    )
    return response.data[0].embedding


def build_user_prompt(question, retrieved_chunks):
    """Costruisce il prompt per il modello, includendo i chunk recuperati come contesto."""
    context_blocks = [
        f"[Documento {i} — categoria: {metadata['categoria']}, fonte: {metadata['fonte']}]\n"
        f"{document}"
        for i, (_id, document, metadata) in enumerate(retrieved_chunks, start=1)
    ]
    context = "\n\n---\n\n".join(context_blocks)

    return (
        f"CONTESTO:\n{context}\n\n"
        f"DOMANDA DELL'UTENTE:\n{question}\n\n"
        "Rispondi seguendo le regole del system prompt, citando [Documento N] per ogni affermazione."
    )


def print_sources(retrieved_chunks, category):
    """Stampa l'elenco (senza duplicati) delle fonti usate per la risposta."""
    if category:
        print(f"\n(categoria rilevata: {category})")
    print("--- Fonti ---")
    seen = set()
    for _id, _document, metadata in retrieved_chunks:
        source = f"{metadata['categoria']}/{metadata['fonte']}"
        if source not in seen:
            print(f"- {source}")
            seen.add(source)


def answer_question(question):
    if not config.OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY non impostata. Copia .env.example in .env e compilalo."
        )

    openai_client = OpenAI(api_key=config.OPENAI_API_KEY)
    chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))

    try:
        collection = chroma_client.get_collection(config.COLLECTION_NAME)
    except Exception:
        raise RuntimeError(
            "Nessun vector database trovato. Esegui prima 'python ingest.py'."
        )

    question_embedding = embed_question(question, openai_client)
    bm25_index = retrieval.build_bm25_index(collection)

    retrieved_chunks, category = retrieval.hybrid_retrieve(
        question, question_embedding, collection, bm25_index, openai_client
    )

    if not retrieved_chunks:
        print("Non ho trovato documenti pertinenti nel database.")
        return

    user_prompt = build_user_prompt(question, retrieved_chunks)

    response = openai_client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer = response.choices[0].message.content

    print(answer)
    print_sources(retrieved_chunks, category)


def main():
    if len(sys.argv) < 2:
        print('Uso: python query.py "la tua domanda"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    answer_question(question)


if __name__ == "__main__":
    main()
