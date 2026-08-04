"""
query.py — interrogazione del sistema RAG da linea di comando.

Flusso:
    1. Prende una domanda da linea di comando
    2. Genera l'embedding della domanda con Voyage AI
    3. Recupera i chunk più simili da ChromaDB
    4. Chiede a Claude di rispondere SOLO sulla base di quei chunk, senza
       inventare informazioni
    5. Stampa la risposta e, sotto, le fonti usate

Uso:
    python query.py "come faccio il NIE?"
"""

import sys

import anthropic
import chromadb
import voyageai

import config


# Regole esplicite anti-allucinazione: il vincolo più importante dell'intero
# sistema. Il modello deve rispondere solo dal contesto recuperato e
# dichiarare apertamente quando l'informazione manca.
SYSTEM_PROMPT = """Sei l'assistente di AskSpain, un sistema che aiuta italiani \
trasferiti in Spagna con procedure burocratiche (NIE, empadronamiento, fiscalità \
per autónomo, sanità).

Regole tassative:
- Rispondi SOLO usando le informazioni contenute nei documenti forniti nel contesto.
- Non inventare mai procedure, numeri, requisiti o scadenze non presenti nel contesto.
- Se il contesto non contiene informazioni sufficienti per rispondere (anche solo in \
parte), dillo esplicitamente invece di provare a colmare le lacune con conoscenza generale.
- Rispondi in italiano, in modo chiaro e diretto.
"""


def embed_question(question, voyage_client):
    """Genera l'embedding della domanda, ottimizzato per il retrieval (query vs document)."""
    result = voyage_client.embed(
        texts=[question],
        model=config.VOYAGE_MODEL,
        input_type="query",
    )
    return result.embeddings[0]


def retrieve_chunks(question_embedding, collection, n_results=config.N_RESULTS):
    """Recupera i chunk più simili alla domanda dal vector database."""
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results,
    )
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    return list(zip(documents, metadatas))


def build_user_prompt(question, retrieved_chunks):
    """Costruisce il prompt per Claude, includendo i chunk recuperati come contesto."""
    context_blocks = [
        f"[Documento {i} — categoria: {metadata['categoria']}, fonte: {metadata['fonte']}]\n"
        f"{document}"
        for i, (document, metadata) in enumerate(retrieved_chunks, start=1)
    ]
    context = "\n\n---\n\n".join(context_blocks)

    return (
        f"CONTESTO:\n{context}\n\n"
        f"DOMANDA DELL'UTENTE:\n{question}\n\n"
        "Rispondi seguendo le regole del system prompt."
    )


def print_sources(retrieved_chunks):
    """Stampa l'elenco (senza duplicati) delle fonti usate per la risposta."""
    print("\n--- Fonti ---")
    seen = set()
    for _, metadata in retrieved_chunks:
        source = f"{metadata['categoria']}/{metadata['fonte']}"
        if source not in seen:
            print(f"- {source}")
            seen.add(source)


def answer_question(question):
    if not config.VOYAGE_API_KEY:
        raise RuntimeError(
            "VOYAGE_API_KEY non impostata. Copia .env.example in .env e compilalo."
        )
    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError(
            "ANTHROPIC_API_KEY non impostata. Copia .env.example in .env e compilalo."
        )

    voyage_client = voyageai.Client(api_key=config.VOYAGE_API_KEY)
    anthropic_client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))

    try:
        collection = chroma_client.get_collection(config.COLLECTION_NAME)
    except Exception:
        raise RuntimeError(
            "Nessun vector database trovato. Esegui prima 'python ingest.py'."
        )

    question_embedding = embed_question(question, voyage_client)
    retrieved_chunks = retrieve_chunks(question_embedding, collection)

    if not retrieved_chunks:
        print("Non ho trovato documenti pertinenti nel database.")
        return

    user_prompt = build_user_prompt(question, retrieved_chunks)

    response = anthropic_client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    answer = response.content[0].text

    print(answer)
    print_sources(retrieved_chunks)


def main():
    if len(sys.argv) < 2:
        print('Uso: python query.py "la tua domanda"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    answer_question(question)


if __name__ == "__main__":
    main()
