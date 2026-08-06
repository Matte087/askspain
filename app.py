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
"""

import hmac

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


def format_source_link(source):
    """
    Formatta una fonte per il riepilogo "Fonti:" sotto la risposta.

    Tollerante a forme diverse da {"label": ..., "url": ...} (dict senza
    "url", o una semplice stringa) invece di assumere la forma esatta
    prodotta da engine.unique_sources: un riepilogo malformato non deve mai
    far crashare l'intera risposta già generata.
    """
    if not isinstance(source, dict):
        return str(source)
    url = source.get("url")
    label = source.get("label") or "fonte"
    return f"[{label}]({url})" if url else label


st.set_page_config(page_title="AskSpain", page_icon="🇪🇸")

st.title("🇪🇸 AskSpain")
st.caption(
    "Assistente per italiani che si trasferiscono in Spagna — NIE, empadronamiento, "
    "fiscalità per autónomo, sanità. Risponde solo sulla base di documenti verificati, "
    "citando sempre le fonti."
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

        caption_parts = []
        if result["category"]:
            caption_parts.append(f"Categoria: {result['category']}")
        if result["sources"]:
            # st.caption renderizza Markdown: i link restano cliccabili
            # anche nel riepilogo fonti, oltre che nelle citazioni inline
            # generate dal modello nel corpo della risposta.
            #
            # Ogni fonte è normalizzata in engine.unique_sources a un dict
            # {"label", "url"}, ma qui restiamo tolleranti anche a un
            # formato inatteso (es. una stringa "categoria/fonte.md", come
            # nella versione precedente alle citazioni con link cliccabili)
            # invece di far crashare l'intera risposta per un riepilogo
            # secondario.
            links = [format_source_link(s) for s in result["sources"]]
            caption_parts.append("Fonti: " + " · ".join(links))
        if caption_parts:
            st.caption(" · ".join(caption_parts))

    st.session_state.history.append(("user", question))
    st.session_state.history.append(("assistant", result["answer"]))
    st.session_state.question_count += 1

    if not st.session_state.pro_unlocked and st.session_state.question_count >= MAX_QUESTIONS_PER_SESSION:
        st.rerun()  # forza subito lo stato "limite raggiunto", invece di aspettare il prossimo input
