"""
app.py — interfaccia web di AskSpain (Streamlit), Fase 3.

Interfaccia di chat con memoria di conversazione: ogni sessione utente
mantiene il proprio storico in st.session_state, mentre client OpenAI/
ChromaDB e indice BM25 (costosi da creare) sono condivisi tra le sessioni
tramite st.cache_resource. Ogni turno richiama lo stesso motore RAG
(engine.py) usato dalla CLI (query.py) — nessuna logica duplicata.

Uso in locale:
    streamlit run app.py

Nota sul deploy: chroma_db/ è intenzionalmente escluso da git (rigenerabile,
binario — vedi .gitignore), quindi su una piattaforma di hosting non esiste
al primo avvio. In quel caso l'app esegue l'ingestion automaticamente a
partire dai documenti verificati in data/, invece di richiedere all'utente
di lanciare ingest.py a mano prima di poter usare la demo.

Nota sullo stile: l'aspetto (CSS_STYLE più sotto) è puro restyling via
st.markdown(unsafe_allow_html=True) sopra i componenti nativi di Streamlit
— i data-testid usati nei selettori (stChatMessage, stChatMessageContent,
stSidebar, stExpander, stAlert...) sono verificati contro la struttura DOM
reale della versione di Streamlit installata (vedi requirements.txt), non
indovinati: possono cambiare in una major version futura di Streamlit.
"""

import hmac
import html

import streamlit as st

import config
import engine
import ingest

# Limite di domande per sessione: questa è una demo pubblica, non un servizio
# con autenticazione o quote per utente — senza un tetto, una sessione sola
# potrebbe generare un numero illimitato di chiamate a pagamento verso
# OpenAI. Il limite si azzera semplicemente ricaricando la pagina (nuova
# sessione), volutamente: non serve a impedire l'uso, solo a contenere il
# costo di un abuso involontario o di un bot.
MAX_QUESTIONS_PER_SESSION = 10

# Icona + etichetta breve per il badge di categoria mostrato sotto ogni
# risposta, al posto del testo semplice "Categoria: nie". Solo estetico:
# le chiavi sono le stesse di config.CATEGORIES, il valore descrittivo
# esteso per il classificatore resta in retrieval.CATEGORY_LABELS.
CATEGORY_DISPLAY = {
    "nie": ("🪪", "NIE"),
    "empadronamiento": ("🏠", "Empadronamiento"),
    "fiscalita_autonomo": ("💼", "Fiscalità autónomo"),
    "sanita": ("🏥", "Sanità"),
}

# --- Stile: bianco/nero/grigio con un solo accento (rosso mattone
# desaturato, un richiamo alla Spagna senza essere vistoso). Font di
# sistema (nessun caricamento esterno: niente CDN da cui dipendere in
# produzione) — serif per i titoli, sans-serif per il corpo testo.
CSS_STYLE = """
<style>
:root {
    --ink: #1a1a1a;
    --ink-muted: #6f6b68;
    --bg: #ffffff;
    --bg-subtle: #f7f6f4;
    --border: #e6e2df;
    --accent: #9c3d35;
    --accent-soft: #f4e7e5;
    --font-serif: Georgia, "Iowan Old Style", "Palatino Linotype", "Times New Roman", serif;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
}

/* --- Layout generale: colonna centrale, molto spazio bianco --- */
[data-testid="stAppViewContainer"] {
    background: var(--bg);
}
.block-container {
    max-width: 760px;
    padding-top: 2.5rem;
    padding-bottom: 7rem;
}
html, body, [class*="css"] {
    font-family: var(--font-sans);
    color: var(--ink);
}

/* --- Header --- */
.app-header {
    margin-bottom: 2rem;
    padding-bottom: 1.5rem;
    border-bottom: 1px solid var(--border);
}
.app-header-title {
    font-family: var(--font-serif);
    font-size: 2.4rem;
    font-weight: 400;
    letter-spacing: 0.02em;
    color: var(--ink);
    margin: 0 0 0.5rem 0;
}
.app-header-title .flag {
    font-size: 1.9rem;
    margin-right: 0.5rem;
    vertical-align: middle;
}
.app-header-subtitle {
    font-family: var(--font-sans);
    font-size: 0.95rem;
    line-height: 1.6;
    color: var(--ink-muted);
    margin: 0;
    max-width: 46rem;
}

/* --- Sidebar (Accesso pro) --- */
[data-testid="stSidebar"] {
    background: var(--bg-subtle);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 2rem;
}
[data-testid="stExpander"] {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    font-family: var(--font-sans);
    font-size: 0.9rem;
    color: var(--ink-muted);
    padding: 0.6rem 0.9rem;
}
[data-testid="stExpander"] summary:hover {
    color: var(--accent);
}
[data-testid="stExpanderDetails"] {
    padding: 0 0.4rem 0.6rem;
}
[data-testid="stSidebar"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px var(--accent) !important;
}

/* --- Alert (successo/errore/warning): stessa palette, nessun colore
   semaforico — l'accento fa da segnale unico per errore/attenzione. --- */
[data-testid="stAlertContainer"] {
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--bg-subtle);
}
[data-testid="stAlertContentSuccess"] {
    color: var(--ink);
}
[data-testid="stAlertContentSuccess"] svg {
    color: var(--ink-muted);
}
[data-testid="stAlertContentError"],
[data-testid="stAlertContentWarning"] {
    color: var(--accent);
}
[data-testid="stAlertContentError"] [data-testid="stMarkdownContainer"],
[data-testid="stAlertContentWarning"] [data-testid="stMarkdownContainer"] {
    color: var(--ink);
}
[data-testid="stAlertContentError"] svg,
[data-testid="stAlertContentWarning"] svg {
    color: var(--accent);
}

/* --- Bolle della chat --- */
[data-testid="stChatMessage"] {
    background: transparent;
    border: none;
    box-shadow: none;
    padding: 0;
    margin-bottom: 1.4rem;
    display: flex;
    gap: 0;
}
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
    display: none;
}
[data-testid="stChatMessageContent"] {
    max-width: 78%;
    border-radius: 18px;
    padding: 0.9rem 1.2rem;
}
[data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] p {
    margin-bottom: 0.5rem;
    line-height: 1.55;
    font-size: 0.96rem;
}
[data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] p:last-child {
    margin-bottom: 0;
}
[data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] ul,
[data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] ol {
    padding-left: 1.3rem;
    margin-bottom: 0.5rem;
}

/* utente: bolla scura, allineata a destra */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    justify-content: flex-end;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    background: var(--ink);
    border-bottom-right-radius: 4px;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] p {
    color: #fafafa;
}

/* assistente: bolla chiara, bordo sottile, allineata a sinistra */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    justify-content: flex-start;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
    background: var(--bg);
    border: 1px solid var(--border);
    border-bottom-left-radius: 4px;
}

/* link (citazioni inline nel corpo della risposta): niente blu/sottolineato
   di default, accento discreto */
[data-testid="stChatMessageContent"] a {
    color: var(--accent);
    text-decoration: none;
    border-bottom: 1px solid var(--accent-soft);
}
[data-testid="stChatMessageContent"] a:hover {
    border-bottom-color: var(--accent);
}

/* --- Badge di categoria + chip delle fonti, sotto la risposta --- */
.message-footer {
    margin-top: 0.5rem;
    padding-top: 0.6rem;
    border-top: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
}
.category-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--accent);
    background: var(--accent-soft);
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
    white-space: nowrap;
}
.source-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    font-size: 0.78rem;
    color: var(--ink-muted);
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
    text-decoration: none;
    white-space: nowrap;
    transition: border-color 0.15s ease, color 0.15s ease;
}
a.source-chip:hover {
    border-color: var(--accent);
    color: var(--accent);
}
.source-chip-nolink {
    font-style: italic;
}

/* --- Input della chat --- */
[data-testid="stChatInput"] {
    border: 1px solid var(--border);
    border-radius: 14px;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent);
}
[data-testid="stChatInputSubmitButton"] {
    color: var(--ink);
}
</style>
"""


def render_category_badge(category):
    """Badge icona + etichetta breve per la categoria rilevata, es. '🪪 NIE'."""
    icon, label = CATEGORY_DISPLAY.get(category, ("📄", category))
    return f'<span class="category-badge">{icon} {html.escape(label)}</span>'


def render_source_chip(source):
    """
    Formatta una fonte come "chip" cliccabile (icona 🔗 + etichetta) per il
    riepilogo sotto la risposta, invece di un link blu sottolineato standard.

    Tollerante a forme diverse da {"label": ..., "url": ...} (dict senza
    "url", o una semplice stringa) invece di assumere la forma esatta
    prodotta da engine.unique_sources: un riepilogo malformato non deve mai
    far crashare l'intera risposta già generata. Testo e URL sono sempre
    HTML-escaped prima di finire nel markup (unsafe_allow_html=True).
    """
    if not isinstance(source, dict):
        return f'<span class="source-chip source-chip-nolink">{html.escape(str(source))}</span>'

    url = source.get("url")
    label = html.escape(source.get("label") or "fonte")
    if url:
        safe_url = html.escape(url, quote=True)
        return (
            f'<a class="source-chip" href="{safe_url}" target="_blank" '
            f'rel="noopener noreferrer">🔗 {label}</a>'
        )
    return f'<span class="source-chip source-chip-nolink">{label}</span>'


def render_message_footer(category, sources):
    """Costruisce il footer (badge categoria + chip fonti) sotto una risposta."""
    parts = []
    if category:
        parts.append(render_category_badge(category))
    for source in sources:
        parts.append(render_source_chip(source))
    return f'<div class="message-footer">{"".join(parts)}</div>' if parts else ""


st.set_page_config(page_title="AskSpain", page_icon="🇪🇸")
st.markdown(CSS_STYLE, unsafe_allow_html=True)

st.markdown(
    """
    <div class="app-header">
        <p class="app-header-title"><span class="flag">🇪🇸</span>AskSpain</p>
        <p class="app-header-subtitle">
            Assistente per italiani che si trasferiscono in Spagna — NIE, empadronamiento,
            fiscalità per autónomo, sanità. Risponde solo sulla base di documenti verificati,
            citando sempre le fonti.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not config.RERANK_ENABLED:
    st.caption(
        "ℹ️ Reranking disattivato in questo ambiente (RERANK_ENABLED=false) — "
        "il retrieval usa solo ricerca ibrida vettoriale + keyword, senza il "
        "passaggio finale di reranking con cross-encoder."
    )

if not config.OPENAI_API_KEY:
    st.error(
        "OPENAI_API_KEY non impostata. In locale: copia .env.example in .env e "
        "compilalo. In deploy: configurala nei secrets della piattaforma."
    )
    st.stop()


@st.cache_resource(show_spinner="Caricamento del motore RAG...")
def load_engine():
    try:
        return engine.get_clients()
    except RuntimeError:
        # Prima esecuzione su un ambiente senza chroma_db/ (tipicamente un
        # deploy da zero): la ricostruiamo dai documenti in data/, invece di
        # bloccare l'utente chiedendogli di lanciare ingest.py manualmente.
        ingest.main()
        return engine.get_clients()


try:
    openai_client, collection, bm25_index = load_engine()
except Exception as e:
    st.error(f"Errore nell'inizializzazione del motore RAG: {e}")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []  # lista di tuple (role, content), stesso formato di engine.py
if "question_count" not in st.session_state:
    st.session_state.question_count = 0
if "pro_unlocked" not in st.session_state:
    st.session_state.pro_unlocked = False

# Sblocco "pro": un campo nascosto in un expander chiuso di default nella
# sidebar (non nel flusso principale, per non essere invadente per un
# utente pubblico che non lo usa) per bypassare MAX_QUESTIONS_PER_SESSION
# solo per questa sessione — non un vero sistema di autenticazione, solo un
# modo per l'autore di usare la demo pubblica senza il limite pensato per
# gli utenti anonimi. Il confronto usa hmac.compare_digest invece di "=="
# per evitare timing attack sul codice segreto. Se PRO_ACCESS_CODE non è
# configurato (None), il campo resta visibile ma non sblocca mai nulla.
with st.sidebar.expander("🔓 Accesso pro"):
    pro_code_input = st.text_input(
        "Codice di accesso",
        type="password",
        label_visibility="collapsed",
        placeholder="Codice di accesso",
    )
    if (
        pro_code_input
        and config.PRO_ACCESS_CODE
        and hmac.compare_digest(pro_code_input, config.PRO_ACCESS_CODE)
    ):
        st.session_state.pro_unlocked = True

    if st.session_state.pro_unlocked:
        st.success("Accesso pro attivo: nessun limite di domande per questa sessione.")
    elif pro_code_input:
        st.error("Codice non valido.")

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

limit_reached = (
    not st.session_state.pro_unlocked
    and st.session_state.question_count >= MAX_QUESTIONS_PER_SESSION
)

if limit_reached:
    st.warning(
        f"Hai raggiunto il limite di {MAX_QUESTIONS_PER_SESSION} domande per questa "
        "sessione (demo pubblica, il limite serve a contenere i costi delle API). "
        "Ricarica la pagina per iniziare una nuova sessione."
    )
elif st.session_state.pro_unlocked:
    st.caption(f"Domande in questa sessione: {st.session_state.question_count} (illimitato)")
else:
    st.caption(
        f"Domande in questa sessione: {st.session_state.question_count}/{MAX_QUESTIONS_PER_SESSION}"
    )

question = st.chat_input(
    "Fai una domanda su NIE, empadronamiento, fiscalità o sanità..."
    if not limit_reached
    else "Limite di domande raggiunto per questa sessione",
    disabled=limit_reached,
)

if question and not limit_reached:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Cerco nei documenti..."):
            result = engine.answer_question(
                st.session_state.history, question, openai_client, collection, bm25_index
            )
        st.markdown(result["answer"])

        footer_html = render_message_footer(result["category"], result["sources"])
        if footer_html:
            st.markdown(footer_html, unsafe_allow_html=True)

    st.session_state.history.append(("user", question))
    st.session_state.history.append(("assistant", result["answer"]))
    st.session_state.question_count += 1

    if not st.session_state.pro_unlocked and st.session_state.question_count >= MAX_QUESTIONS_PER_SESSION:
        st.rerun()  # forza subito lo stato "limite raggiunto", invece di aspettare il prossimo input
