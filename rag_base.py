import os
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv
from openai import OpenAI


SEPARATOR = "###"


def load_documents(directory: Path) -> tuple[list[str], list[dict], list[str]]:
    """Legge i file .txt e li divide in blocchi separati da ###."""
    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    current_id = 0

    if not directory.exists():
        raise FileNotFoundError(
            f"La cartella {directory} non esiste. "
            "Crea la cartella e inserisci almeno un file .txt."
        )

    for path in sorted(directory.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        chunks = text.replace("\n", " ").split(SEPARATOR)

        for chunk in chunks:
            cleaned = " ".join(chunk.split())

            if not cleaned:
                continue

            documents.append(cleaned)
            metadatas.append({"source": path.name})
            ids.append(str(current_id))
            current_id += 1

    if not documents:
        raise ValueError("Non sono stati trovati documenti utilizzabili.")

    return documents, metadatas, ids


def build_context(results: dict) -> str:
    """Trasforma i risultati Chroma in un contesto leggibile dal modello."""
    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    context_parts: list[str] = []

    for index, document in enumerate(documents[0]):
        metadata = metadatas[0][index] if metadatas[0] else {}
        source = metadata.get("source", "sorgente sconosciuta")

        context_parts.append(
            f"DOCUMENTO {index + 1}\n"
            f"Fonte: {source}\n"
            f"Contenuto: {document}"
        )

    return "\n\n".join(context_parts)


def main() -> None:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    chat_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
    embedding_model = os.getenv(
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-small",
    )

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY non trovata. "
            "Copia .env.example in .env e inserisci una chiave valida."
        )

    # 1. Lettura e chunking dei documenti
    documents_dir = Path(__file__).parent / "resumes"
    documents, metadatas, ids = load_documents(documents_dir)

    print(f"Chunk caricati: {len(documents)}")
    print(f"Primo metadato: {metadatas[0]}")

    # 2. Embedding OpenAI + database vettoriale Chroma
    embedding_function = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name=embedding_model,
    )

    # PersistentClient conserva il mio database nella cartella chroma_db.
    chroma_client = chromadb.PersistentClient(
        path=str(Path(__file__).parent / "chroma_db")
    )

    collection = chroma_client.get_or_create_collection(
        name="curriculum",
        embedding_function=embedding_function,
    )

    # upsert mi evita errori quando si rilancia lo script con gli stessi ID.
    collection.upsert(
        documents=documents,
        metadatas=metadatas,
        ids=ids,
    )

    # 3. Domanda dell'utente e ricerca per similarità vettoriale
    user_question = input(
        "\nScrivi la tua richiesta "
        "(Invio per usare l'esempio del video):\n> "
    ).strip()

    if not user_question:
        user_question = "Mi serve qualcuno per promuovere il mio prodotto"

    results = collection.query(
        query_texts=[user_question],
        n_results=min(2, len(documents)),
        include=["documents", "metadatas", "distances"],
    )

    print("\nRISULTATI DELLA RICERCA VETTORIALE")
    print(results)

    # 4. Preparazione del prompt con il contesto recuperato
    context = build_context(results)

    prompt = f"""
Dato il seguente contesto:

{context}

Rispondi alla domanda dell'utente:
{user_question}

Spiega quale profilo è il più adatto e perché.
Argomenta la scelta utilizzando esclusivamente le informazioni presenti
nel contesto. Se il contesto non è sufficiente, dichiaralo chiaramente.
""".strip()

    # 5. Generazione della risposta con un modello di linguaggio
    client = OpenAI(api_key=api_key)

    completion = client.chat.completions.create(
        model=chat_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Sei un assistente HR specializzato nella ricerca "
                    "e nella selezione di profili professionali."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    )

    print("\nRISPOSTA DEL RAG")
    print(completion.choices[0].message.content)


if __name__ == "__main__":
    main()
