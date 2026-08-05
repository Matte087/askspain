"""
retrieval.py — retrieval avanzato per query.py (Fase 2).

Pipeline, in ordine:
    1. classify_category  — instrada la domanda verso una categoria specifica,
       se riconoscibile, per filtrare il rumore (metadata filtering)
    2. vector_search + keyword_search — ricerca ibrida: la ricerca vettoriale
       coglie la similarità semantica, la ricerca BM25 coglie i termini esatti
       (es. "NIE", "TIE", "Modelo 130") che l'embedding può diluire
    3. reciprocal_rank_fusion — combina le due liste ordinate in un unico
       pool di candidati, senza bisogno di confrontare punteggi non
       comparabili tra loro (cosine similarity vs punteggio BM25)
    4. rerank — un cross-encoder locale valuta ogni coppia (domanda, chunk)
       congiuntamente, più precisamente della ricerca vettoriale, per
       scegliere i chunk finali da passare al modello generativo

Ogni funzione fa un solo passo della pipeline ed è testabile in isolamento
(utile in vista della Fase 5, quando serviranno delle eval sul retrieval).
"""

import re

import config

_cross_encoder = None


def tokenize(text):
    """Tokenizzazione semplice per BM25: minuscolo, sequenze alfanumeriche."""
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def build_bm25_index(collection):
    """
    Costruisce un indice BM25 a partire da tutti i chunk presenti in ChromaDB.

    Viene ricostruito a ogni esecuzione di query.py invece di essere
    persistito su disco: con questi volumi di documenti (decine/centinaia di
    chunk) il costo è trascurabile, ed evita il rischio di un indice BM25
    disallineato rispetto a ChromaDB dopo una re-ingestion.
    """
    from rank_bm25 import BM25Okapi

    data = collection.get(include=["documents", "metadatas"])
    ids = data["ids"]
    documents = data["documents"]
    metadatas = data["metadatas"]

    tokenized_corpus = [tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)

    return bm25, ids, documents, metadatas


def get_cross_encoder():
    """Carica il cross-encoder locale (lazy, una sola volta per esecuzione)."""
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(config.CROSS_ENCODER_MODEL)
    return _cross_encoder


CATEGORY_LABELS = {
    "nie": "NIE — numero identificativo per stranieri, richiesta, cita previa",
    "empadronamiento": "Empadronamiento — iscrizione anagrafica comunale (padrón)",
    "fiscalita_autonomo": "Fiscalità per autónomo — tasse, IRPF, IVA, Seguridad Social/RETA",
    "sanita": "Sanità — Tarjeta Sanitaria, Convenio Especial, accesso al SNS",
}

CLASSIFIER_SYSTEM_PROMPT = (
    "Classifica la domanda dell'utente in una delle seguenti categorie di "
    "AskSpain, un assistente per italiani che si trasferiscono in Spagna:\n\n"
    + "\n".join(f"- {key}: {label}" for key, label in CATEGORY_LABELS.items())
    + "\n\nRispondi con UNA SOLA PAROLA: la chiave della categoria più "
    'pertinente (es. "nie"), oppure "nessuna" se la domanda è ambigua, '
    "generica, tocca più categorie insieme, o non riguarda nessuna di "
    "queste. Non aggiungere altro testo, solo la parola."
)


def classify_category(question, openai_client):
    """
    Instrada la domanda verso una categoria specifica, se riconoscibile, per
    filtrare il retrieval e ridurre il rumore di chunk irrilevanti (es. non
    cercare in sanità se la domanda riguarda le tasse).

    In caso di dubbio (risposta fuori dall'elenco, domanda ambigua) non
    applica alcun filtro: è meglio recuperare da tutte le categorie che
    rischiare di escludere quella giusta per un errore di classificazione.
    """
    response = openai_client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=0,
        max_tokens=10,
    )
    answer = response.choices[0].message.content.strip().lower()
    return answer if answer in config.CATEGORIES else None


def vector_search(question_embedding, collection, n, category=None):
    """Ricerca vettoriale in ChromaDB, opzionalmente filtrata per categoria."""
    where = {"categoria": category} if category else None
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n,
        where=where,
    )
    return list(zip(results["ids"][0], results["documents"][0], results["metadatas"][0]))


def keyword_search(question, bm25_index, n, category=None):
    """
    Ricerca BM25 sull'indice costruito da build_bm25_index, opzionalmente
    filtrata per categoria. Utile soprattutto per termini esatti (sigle,
    nomi di formulari) che la ricerca vettoriale può "diluire" semanticamente.
    """
    bm25, ids, documents, metadatas = bm25_index
    scores = bm25.get_scores(tokenize(question))
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    results = []
    for i in ranked_indices:
        if category and metadatas[i]["categoria"] != category:
            continue
        if scores[i] <= 0:
            break  # oltre questo punto non c'è più nessuna sovrapposizione lessicale
        results.append((ids[i], documents[i], metadatas[i]))
        if len(results) >= n:
            break
    return results


def reciprocal_rank_fusion(rankings, k=config.RRF_K):
    """
    Combina più liste ordinate di risultati (es. vettoriale + BM25) in
    un'unica lista fusa, senza duplicati, usando la Reciprocal Rank Fusion:
    ogni elemento riceve un punteggio 1/(k + rank) per ciascuna lista in cui
    compare, sommato tra le liste. Evita di dover confrontare punteggi non
    comparabili tra loro (cosine similarity vs punteggio BM25).
    """
    scores = {}
    items = {}
    for ranking in rankings:
        for rank, (id_, document, metadata) in enumerate(ranking):
            scores[id_] = scores.get(id_, 0.0) + 1.0 / (k + rank + 1)
            items[id_] = (document, metadata)

    fused_ids = sorted(scores, key=lambda id_: scores[id_], reverse=True)
    return [(id_, *items[id_]) for id_ in fused_ids]


def rerank(question, candidates, n):
    """
    Riordina i candidati con un cross-encoder locale: a differenza della
    ricerca vettoriale (che confronta due embedding calcolati separatamente),
    il cross-encoder valuta la coppia (domanda, chunk) congiuntamente, ed è
    quindi più preciso — ma troppo lento per essere usato su tutta la
    collection, per questo si applica solo al pool ristretto di candidati
    prodotto dalla ricerca ibrida.
    """
    if not candidates:
        return []

    cross_encoder = get_cross_encoder()
    pairs = [(question, document) for _, document, _ in candidates]
    scores = cross_encoder.predict(pairs)

    reranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
    return [candidate for candidate, _ in reranked[:n]]


def hybrid_retrieve(question, question_embedding, collection, bm25_index, openai_client):
    """
    Orchestratore dell'intera pipeline di retrieval avanzato: classificazione
    della categoria, ricerca ibrida, fusione RRF, reranking finale (se
    config.RERANK_ENABLED — altrimenti ci si ferma all'ordine fuso da RRF,
    vedi config.py per il perché di questo fallback).

    Ritorna una lista di (id, document, metadata) — stesso formato usato dal
    resto di query.py, così build_user_prompt e print_sources non cambiano.
    """
    category = classify_category(question, openai_client)

    vector_results = vector_search(
        question_embedding, collection, config.CANDIDATE_POOL_SIZE, category
    )
    keyword_results = keyword_search(question, bm25_index, config.CANDIDATE_POOL_SIZE, category)

    fused = reciprocal_rank_fusion([vector_results, keyword_results])

    if config.RERANK_ENABLED:
        results = rerank(question, fused, config.N_RESULTS)
    else:
        results = fused[: config.N_RESULTS]

    return results, category
