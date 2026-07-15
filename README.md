# RAG Base con Python, Chroma e OpenAI

Questo progetto riproduce il flusso mostrato nel video:

1. lettura dei curriculum `.txt`;
2. suddivisione in chunk usando `###`;
3. creazione degli embedding;
4. salvataggio dei documenti in Chroma;
5. ricerca per similarità vettoriale;
6. costruzione del prompt con il contesto recuperato;
7. risposta finale del modello OpenAI.

## 1. Apri il Terminale

```bash
cd ~/Desktop
mkdir rag-base
cd rag-base
```

In alternativa, decomprimi questo progetto e apri la sua cartella nel Terminale.

## 2. Crea il virtual environment

Su macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Quando è attivo, nel Terminale vedrai `(.venv)`.

## 3. Installa le dipendenze

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Configura la chiave API

```bash
cp .env.example .env
```

Apri `.env` e sostituisci il testo di esempio con una NUOVA chiave:

```env
OPENAI_API_KEY=sk-...
OPENAI_CHAT_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

Non inserire mai `.env` su GitHub.

## 5. Avvia il progetto

```bash
python rag_base.py
```

Domanda di esempio:

```text
Mi serve qualcuno per promuovere il mio prodotto
```

Il sistema dovrebbe recuperare soprattutto il curriculum marketing e passarlo
al modello come contesto.

## 6. Disattiva il virtual environment

```bash
deactivate
```

## Struttura

```text
rag_base_project/
├── .env.example
├── .gitignore
├── README.md
├── rag_base.py
├── requirements.txt
└── resumes/
    ├── curriculum-cybersecurity.txt
    ├── curriculum-marketing.txt
    └── curriculum-web.txt
```

## Nota

Nel video viene usato `collection.add()`. In questo progetto è stato usato
`collection.upsert()` per poter eseguire più volte lo script senza ricevere
l'errore relativo agli ID già presenti.
