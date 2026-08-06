"""
engine.py — motore RAG condiviso tra query.py (CLI) e app.py (interfaccia web).

Incapsula l'intera pipeline "storico conversazione + domanda -> risposta":
riformulazione della domanda in forma autonoma, classificazione della
categoria, retrieval ibrido, reranking, generazione della risposta. Sia la
CLI sia l'interfaccia Streamlit richiamano le stesse funzioni, per evitare
di duplicare la logica di orchestrazione in due punti diversi.
"""

import json

import chromadb
from openai import OpenAI

import config
import retrieval


# Stesse regole anti-allucinazione della Fase 1/2, con citazioni ora come
# link Markdown alle fonti ufficiali reali (Fase 3) invece del generico
# "[Documento N]" — vedi build_user_prompt per come le URL arrivano nel
# contesto e ingest.py per come vengono estratte dai documenti.
SYSTEM_PROMPT = """Sei l'assistente di AskSpain, un sistema che aiuta italiani \
trasferiti in Spagna con procedure burocratiche (NIE, empadronamiento, fiscalità \
per autónomo, sanità).

Regole tassative:
- Rispondi SOLO usando le informazioni contenute nei documenti forniti nel contesto.
- Non inventare mai procedure, numeri, requisiti o scadenze non presenti nel contesto.
- Se il contesto non contiene informazioni sufficienti per rispondere (anche solo in \
parte), dillo esplicitamente invece di provare a colmare le lacune con conoscenza generale.
- Dopo ogni affermazione tratta dal contesto, cita la fonte con un link Markdown \
[testo descrittivo](URL), usando ESATTAMENTE una delle URL ufficiali elencate per quel \
documento nel contesto (sezione "Fonti disponibili") — non modificarle, non abbreviarle, \
non inventarne di nuove. Il testo del link deve nominare il modulo, l'ente o l'argomento \
specifico a cui si riferisce l'affermazione (es. "Formulario EX-15", "Tarjeta Sanitaria \
Individual"), mai un'etichetta generica come "Documento N" o "fonte".
- Se per il documento da cui prendi un'informazione non è disponibile nessuna URL (viene \
indicato esplicitamente nel contesto), cita comunque la fonte a parole, tra parentesi, \
senza creare un link e senza inventare un indirizzo (es. "(fonte: Ley 35/2006 del IRPF)").
- Rispondi in italiano, in modo chiaro e diretto.
"""

CONDENSE_SYSTEM_PROMPT = """Riformula l'ultima domanda dell'utente in una domanda \
autonoma e completa, incorporando il contesto necessario dallo storico della \
conversazione, così che sia comprensibile anche senza i messaggi precedenti (es. \
"e per i pensionati?" dopo una domanda sulla sanità -> "quali regole si applicano ai \
pensionati per l'accesso alla sanità pubblica in Spagna?").

Se la domanda è già autonoma e non richiede contesto aggiuntivo, restituiscila \
invariata. Rispondi SOLO con la domanda riformulata, in italiano, senza altro testo \
né spiegazioni."""

# Quanti turni precedenti (domanda+risposta) includere nel prompt finale al
# modello, oltre al turno corrente: limita la crescita del prompt in
# conversazioni lunghe, mantenendo comunque continuità conversazionale.
MAX_HISTORY_TURNS = 3


def get_clients():
    """
    Crea i client OpenAI/ChromaDB e costruisce l'indice BM25.

    Va richiamata una sola volta per processo (sia in query.py sia in
    app.py) e i risultati vanno riusati tra i vari turni della stessa
    conversazione, invece di ricrearli a ogni domanda.
    """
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

    bm25_index = retrieval.build_bm25_index(collection)
    return openai_client, collection, bm25_index


def embed_question(question, openai_client):
    """Genera l'embedding della domanda con lo stesso modello usato in ingestion."""
    response = openai_client.embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=[question],
    )
    return response.data[0].embedding


def condense_question(history, question, openai_client):
    """
    Riformula la domanda corrente in una forma autonoma, incorporando il
    contesto necessario dallo storico. È un passaggio necessario perché il
    retrieval si basa sul testo della domanda: senza riformulazione, una
    domanda di follow-up come "e per i pensionati?" recupererebbe chunk
    poco pertinenti, perché da sola non menziona l'argomento di cui si sta
    parlando.
    """
    if not history:
        return question

    history_text = "\n".join(
        f"{'Utente' if role == 'user' else 'Assistente'}: {content}"
        for role, content in history[-2 * MAX_HISTORY_TURNS :]
    )
    response = openai_client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": CONDENSE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"STORICO CONVERSAZIONE:\n{history_text}\n\nULTIMA DOMANDA:\n{question}",
            },
        ],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def parse_document_sources(metadata):
    """
    Decodifica la lista di fonti ufficiali di un documento dai metadata del
    chunk (salvata come JSON da ingest.py — vedi ingest.parse_sources).
    Ritorna [] se il campo manca o non è valido (es. chroma_db/ generato
    prima di questa modifica: fallback silenzioso, non un errore fatale).

    Ogni elemento ritornato è garantito un dict con le chiavi "label" e
    "url" (anche se il JSON originale ne ha una malformata o mancante):
    unique_sources/format_sources_for_prompt si aspettano questa forma, e
    senza questa normalizzazione un dato non allineato allo schema atteso
    (es. una voce senza "url") causerebbe un KeyError/TypeError più a valle
    invece di essere semplicemente ignorato o corretto qui.
    """
    try:
        raw = json.loads(metadata.get("fonti_ufficiali", "[]"))
    except (TypeError, ValueError):
        return []

    if not isinstance(raw, list):
        return []

    return [
        {"label": item.get("label") or "fonte", "url": item.get("url") or None}
        for item in raw
        if isinstance(item, dict)
    ]


def format_sources_for_prompt(sources):
    """Formatta le fonti di un documento per il blocco di contesto del prompt."""
    if not sources:
        return "nessuna URL disponibile per questo documento"
    return "; ".join(
        f"{s['label']} — {s['url']}" if s["url"] else f"{s['label']} (nessun URL disponibile)"
        for s in sources
    )


def build_user_prompt(standalone_question, retrieved_chunks):
    """Costruisce il prompt per il modello, includendo i chunk recuperati come contesto."""
    context_blocks = [
        f"[Documento {i} — categoria: {metadata['categoria']}, fonte: {metadata['fonte']}, "
        f"Fonti disponibili: {format_sources_for_prompt(parse_document_sources(metadata))}]\n"
        f"{document}"
        for i, (_id, document, metadata) in enumerate(retrieved_chunks, start=1)
    ]
    context = "\n\n---\n\n".join(context_blocks)

    return (
        f"CONTESTO:\n{context}\n\n"
        f"DOMANDA DELL'UTENTE:\n{standalone_question}\n\n"
        "Rispondi seguendo le regole del system prompt, citando ogni affermazione con un "
        "link Markdown alla fonte ufficiale corrispondente (o a parole se il documento non "
        "ha nessuna URL disponibile)."
    )


def unique_sources(retrieved_chunks):
    """
    Ritorna l'elenco (senza duplicati, in ordine) delle fonti ufficiali dei
    documenti recuperati, come {"label": ..., "url": ...} — usato per il
    riepilogo fonti sotto la risposta (app.py/query.py), in aggiunta alle
    citazioni inline che il modello inserisce nel testo.
    """
    sources = []
    seen = set()
    for _id, _document, metadata in retrieved_chunks:
        doc_sources = parse_document_sources(metadata) or [
            # Fallback per chunk senza "fonti_ufficiali" nei metadata
            # (chroma_db/ generato prima di questa modifica).
            {"label": f"{metadata['categoria']}/{metadata['fonte']}", "url": None}
        ]
        for source in doc_sources:
            key = source["url"] or source["label"]
            if key not in seen:
                sources.append(source)
                seen.add(key)
    return sources


def answer_question(history, question, openai_client, collection, bm25_index):
    """
    Orchestratore principale: dato lo storico della conversazione e la
    nuova domanda, ritorna un dict con la risposta e i metadati utili a
    mostrarla (categoria rilevata, domanda riformulata, fonti usate).

    `history` è una lista di tuple (role, content) in ordine cronologico,
    con role in {"user", "assistant"} — stesso formato sia per la CLI sia
    per st.session_state in Streamlit.
    """
    standalone_question = condense_question(history, question, openai_client)

    question_embedding = embed_question(standalone_question, openai_client)
    retrieved_chunks, category = retrieval.hybrid_retrieve(
        standalone_question, question_embedding, collection, bm25_index, openai_client
    )

    if not retrieved_chunks:
        return {
            "answer": "Non ho trovato documenti pertinenti nel database.",
            "category": category,
            "standalone_question": standalone_question,
            "sources": [],
        }

    user_prompt = build_user_prompt(standalone_question, retrieved_chunks)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(
        {"role": role, "content": content}
        for role, content in history[-2 * MAX_HISTORY_TURNS :]
    )
    messages.append({"role": "user", "content": user_prompt})

    response = openai_client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=messages,
    )

    return {
        "answer": response.choices[0].message.content,
        "category": category,
        "standalone_question": standalone_question,
        "sources": unique_sources(retrieved_chunks),
    }
