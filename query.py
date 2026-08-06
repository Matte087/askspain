"""
query.py — interrogazione del sistema RAG da linea di comando.

Due modalità:
    - Con un argomento: singola domanda, senza storico di conversazione
      (comportamento delle fasi precedenti, comodo per test rapidi).
          python query.py "come faccio il NIE?"
    - Senza argomenti: modalità conversazionale interattiva, con memoria di
      contesto tra le domande della stessa sessione (Fase 3).
          python query.py

La logica di retrieval e generazione vive in engine.py, condivisa con
l'interfaccia web (app.py).
"""

import sys

import engine


def format_source(source):
    """
    Formatta una fonte per l'output testuale della CLI.

    Tollerante a forme diverse da {"label": ..., "url": ...} (dict senza
    "url", o una semplice stringa) invece di assumere la forma esatta
    prodotta da engine.unique_sources — vedi la stessa logica in app.py.
    """
    if not isinstance(source, dict):
        return f"- {source}"
    url = source.get("url")
    label = source.get("label") or "fonte"
    return f"- {label}: {url}" if url else f"- {label}"


def print_result(result):
    print(result["answer"])
    if result["category"]:
        print(f"\n(categoria rilevata: {result['category']})")
    if result["sources"]:
        print("--- Fonti ---")
        for source in result["sources"]:
            print(format_source(source))


def run_single_question(question):
    """Modalità a domanda singola: nessuno storico da mantenere tra i turni."""
    openai_client, collection, bm25_index = engine.get_clients()
    result = engine.answer_question([], question, openai_client, collection, bm25_index)
    print_result(result)


def run_interactive():
    """Modalità conversazionale: mantiene lo storico finché non si esce."""
    openai_client, collection, bm25_index = engine.get_clients()

    print("AskSpain — modalità conversazionale. Scrivi 'exit' per uscire.\n")
    history = []

    while True:
        try:
            question = input("Tu: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "esci"}:
            break

        result = engine.answer_question(history, question, openai_client, collection, bm25_index)

        print(f"\nAskSpain: {result['answer']}")
        if result["category"]:
            print(f"(categoria rilevata: {result['category']})")
        if result["sources"]:
            print("Fonti:")
            for source in result["sources"]:
                print(f"  {format_source(source)}")
        print()

        history.append(("user", question))
        history.append(("assistant", result["answer"]))


def main():
    try:
        if len(sys.argv) >= 2:
            run_single_question(" ".join(sys.argv[1:]))
        else:
            run_interactive()
    except RuntimeError as e:
        print(f"Errore: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
