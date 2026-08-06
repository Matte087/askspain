"""
ingest.py — indicizzazione dei documenti sorgente nel vector database.

Flusso:
    1. Legge i file Markdown dentro data/<categoria>/
    2. Divide ogni documento in chunk semantici (per sezione e paragrafo,
       non a caratteri fissi)
    3. Genera l'embedding di ogni chunk con OpenAI (text-embedding-3-small)
    4. Salva chunk + embedding + metadata in ChromaDB (persistente su disco
       nella cartella chroma_db/)

Uso:
    python ingest.py

Nota: ogni esecuzione ricrea la collection da zero, così l'indice riflette
sempre e solo lo stato attuale di data/ (niente chunk "fantasma" di
documenti rimossi o rinominati).
"""

import json
import re
from datetime import date

import chromadb
from openai import OpenAI
from tqdm import tqdm

import config

URL_RE = re.compile(r"https?://\S+")

# Fallback per i bullet della sezione "Fonti ufficiali" che citano una o più
# URL "a passaggio" nel testo, invece del formato pulito "Label: URL" (es.
# "verificare i dettagli aggiornati su https://... e https://..."): in
# quel caso non c'è una label esplicita da associare all'URL, quindi si usa
# il dominio per risalire a un nome leggibile dell'ente.
DOMAIN_LABELS = {
    "sede.policia.gob.es": "Sede Electrónica de la Policía Nacional",
    "www.inclusion.gob.es": "Ministerio de Inclusión, Seguridad Social y Migraciones",
    "consmadrid.esteri.it": "Consolato Generale d'Italia a Madrid",
    "idapadron.ine.es": "INE — normativa sul Padrón Municipal",
    "www.zaragoza.es": "Ayuntamiento de Zaragoza",
    "sede.agenciatributaria.gob.es": "Agencia Tributaria — Sede Electrónica",
    "portal.seg-social.gob.es": "Seguridad Social — Portal Import@ss",
    "www.sanidad.gob.es": "Ministerio de Sanidad",
    "www.comitesmadrid.org": "Com.It.Es. Madrid",
    "www.salute.gov.it": "Ministero della Salute italiano",
}


def read_markdown_files(category_dir):
    """Ritorna la lista dei file .md in una cartella categoria, ordinati per nome."""
    return sorted(category_dir.glob("*.md"))


def split_into_sections(text):
    """
    Divide un documento Markdown in sezioni usando le intestazioni
    (#, ##, ###, ...) come punti di taglio naturali: sono i confini semantici
    che l'autore del documento ha già scelto, più affidabili di un taglio a
    lunghezza fissa.

    Ritorna una lista di tuple (titolo_sezione, contenuto_sezione).
    Il titolo è None per l'eventuale testo prima della prima intestazione.
    """
    header_pattern = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
    matches = list(header_pattern.finditer(text))

    if not matches:
        # Nessuna intestazione: l'intero documento è un'unica sezione
        stripped = text.strip()
        return [(None, stripped)] if stripped else []

    sections = []

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append((None, preamble))

    for i, match in enumerate(matches):
        title = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if content:
            sections.append((title, content))

    return sections


def split_into_paragraphs(text):
    """Divide un blocco di testo in paragrafi, usando le righe vuote come separatore."""
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if p.strip()]


def extract_doc_title(text):
    """Ritorna il titolo di primo livello (# Titolo) del documento, se presente."""
    match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else None


def _domain_label(url):
    """Ritorna un nome leggibile dell'ente a partire dal dominio di una URL."""
    domain = re.sub(r"^https?://", "", url).split("/")[0]
    return DOMAIN_LABELS.get(domain, domain)


def extract_sources_section(text):
    """
    Ritorna il testo grezzo della sezione '## Fonti ufficiali' di un
    documento (solo i bullet, senza la nota finale in corsivo "*Verificato
    il ...*"), o None se il documento non ha questa sezione.
    """
    match = re.search(r"^##\s+Fonti ufficiali\s*$", text, re.MULTILINE)
    if not match:
        return None

    rest = text[match.end() :]
    next_heading = re.search(r"^#{1,6}\s+", rest, re.MULTILINE)
    section = rest[: next_heading.start()] if next_heading else rest

    note = re.search(r"^\*Verificato", section, re.MULTILINE)
    if note:
        section = section[: note.start()]

    return section.strip()


def parse_sources(text):
    """
    Estrae dalla sezione "## Fonti ufficiali" di un documento la lista delle
    fonti citate, come [{"label": ..., "url": ...}, ...] — usata per le
    citazioni con link cliccabili nella risposta finale (vedi engine.py),
    al posto del generico "[Documento N]".

    I bullet ("- ...") possono essere spezzati su più righe (continuazione
    indentata, senza "- " iniziale): vengono prima ricomposti su una riga
    sola. Per ogni bullet:
    - formato pulito "Label: URL" (il caso più comune nei documenti) -> usa
      la label esplicita;
    - una o più URL citate "a passaggio" nel testo, senza una label
      dedicata (es. "verificare su https://... e https://...") -> una fonte
      per URL, con label dedotta dal dominio (DOMAIN_LABELS);
    - nessuna URL (es. un riferimento normativo) -> la fonte viene comunque
      inclusa con url=None, così il modello può citarla a parole invece di
      inventare un link.
    """
    section = extract_sources_section(text)
    if not section:
        return []

    bullets = []
    for line in section.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("- "):
            bullets.append(line[2:].strip())
        elif bullets:
            bullets[-1] += " " + line

    sources = []
    for bullet in bullets:
        urls = [u.rstrip(").,;") for u in URL_RE.findall(bullet)]

        if not urls:
            sources.append({"label": bullet.rstrip(":").strip(), "url": None})
            continue

        clean_label = re.match(r"^(.*?):\s*" + re.escape(urls[0]) + r"\s*$", bullet)
        if len(urls) == 1 and clean_label:
            sources.append({"label": clean_label.group(1).strip(), "url": urls[0]})
        else:
            # Formato prosa con una o più URL senza label dedicata: una
            # fonte per URL, con label dedotta dal dominio.
            for url in urls:
                sources.append({"label": _domain_label(url), "url": url})

    return sources


def build_chunks(title, content, max_chars=config.CHUNK_MAX_CHARS):
    """
    Trasforma una sezione (titolo + contenuto) in uno o più chunk pronti per
    l'embedding.

    I paragrafi vengono accorpati fino a raggiungere max_chars: questo evita
    sia chunk troppo piccoli (poco contesto per il modello) sia troppo grandi
    (retrieval meno preciso). Il titolo della sezione viene ripetuto in ogni
    chunk generato, così ogni chunk resta comprensibile anche isolato dal
    resto del documento.
    """
    header_prefix = f"{title}\n\n" if title else ""

    if len(content) <= max_chars:
        return [f"{header_prefix}{content}"]

    chunks = []
    current = ""
    for paragraph in split_into_paragraphs(content):
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) > max_chars and current:
            chunks.append(f"{header_prefix}{current}")
            current = paragraph
        else:
            current = candidate
    if current:
        chunks.append(f"{header_prefix}{current}")

    return chunks


def chunk_document(text):
    """
    Divide un intero documento Markdown in chunk semantici (sezione -> paragrafi).

    Ogni chunk viene preceduto sia dal titolo del documento (H1) sia dal
    titolo della propria sezione. Senza il titolo del documento, sezioni
    brevi e dense di dati (es. una tabella di costi sotto "## Costo
    mensile") rischiano di non nominare mai l'argomento generale a cui
    appartengono, posizionandosi male nel retrieval semantico rispetto a
    domande che citano il nome della pratica per esteso (es. "quanto costa
    il convenio especial") invece del solo titolo della sezione.
    """
    doc_title = extract_doc_title(text)
    chunks = []
    for title, content in split_into_sections(text):
        if not doc_title or title == doc_title:
            section_title = title or doc_title
        elif title:
            section_title = f"{doc_title} — {title}"
        else:
            section_title = doc_title
        chunks.extend(build_chunks(section_title, content))
    return chunks


def embed_chunks(chunks, openai_client):
    """
    Genera gli embedding per una lista di chunk testuali.

    A differenza di Voyage AI, i modelli di embedding OpenAI (text-embedding-3-*)
    sono simmetrici: non serve distinguere tra embedding "query" e "documento",
    quindi la stessa funzione viene riusata sia in ingestion sia in query.py.
    """
    response = openai_client.embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=chunks,
    )
    return [item.embedding for item in response.data]


def reset_collection(chroma_client):
    """Elimina (se esiste) e ricrea la collection, per un'ingestion pulita."""
    try:
        chroma_client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass  # la collection non esisteva ancora: nulla da eliminare
    return chroma_client.create_collection(config.COLLECTION_NAME)


def ingest_category(category, collection, openai_client, today):
    """Indicizza tutti i documenti di una categoria. Ritorna il numero di chunk salvati."""
    category_dir = config.DATA_DIR / category
    files = read_markdown_files(category_dir)

    if not files:
        print(f"[{category}] nessun documento trovato, salto.")
        return 0

    chunks_saved = 0
    for file_path in tqdm(files, desc=f"[{category}]"):
        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_document(text)

        if not chunks:
            continue

        embeddings = embed_chunks(chunks, openai_client)

        # Le fonti ufficiali sono definite a livello di documento (sezione
        # "## Fonti ufficiali"), non per singolo chunk: si applicano quindi
        # a ogni chunk dello stesso file. ChromaDB accetta solo valori
        # scalari nei metadata, quindi la lista viene serializzata in JSON
        # (vedi engine.py per il parsing lato lettura).
        sources_json = json.dumps(parse_sources(text), ensure_ascii=False)

        ids = [f"{category}__{file_path.stem}__{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "categoria": category,
                "fonte": file_path.name,
                "data_ingestion": today,
                "fonti_ufficiali": sources_json,
            }
            for _ in chunks
        ]

        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        chunks_saved += len(chunks)

    return chunks_saved


def main():
    if not config.OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY non impostata. Copia .env.example in .env e compilalo."
        )

    openai_client = OpenAI(api_key=config.OPENAI_API_KEY)
    chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    collection = reset_collection(chroma_client)

    today = date.today().isoformat()
    total_chunks = 0

    for category in config.CATEGORIES:
        total_chunks += ingest_category(category, collection, openai_client, today)

    print(f"\nIngestion completata: {total_chunks} chunk salvati in {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
