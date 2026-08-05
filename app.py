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

import streamlit as st

import config
import engine
import ingest

st.set_page_config(page_title="AskSpain", page_icon="🇪🇸")

st.title("🇪🇸 AskSpain")
st.caption(
    "Assistente per italiani che si trasferiscono in Spagna — NIE, empadronamiento, "
    "fiscalità per autónomo, sanità. Risponde solo sulla base di documenti verificati, "
    "citando sempre le fonti."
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

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

question = st.chat_input("Fai una domanda su NIE, empadronamiento, fiscalità o sanità...")

if question:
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
            caption_parts.append("Fonti: " + ", ".join(result["sources"]))
        if caption_parts:
            st.caption(" · ".join(caption_parts))

    st.session_state.history.append(("user", question))
    st.session_state.history.append(("assistant", result["answer"]))
