# Simple RAG Project

Ask questions about your own PDF / DOCX / TXT files.

**How it works (3 steps)**
1. `ingest.py` reads files in `documents/`, cuts them into chunks, and saves them in a local database (`chroma_db/`).
2. `chat.py` takes your question and finds the 4 most similar chunks.
3. Those chunks + your question go to GPT-4o mini, which answers from them.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your real OpenAI key inside .env
cp your_file.pdf documents/ # add your documents
python ingest.py            # build the index (re-run when documents change)
streamlit run chat.py       # open http://localhost:8501
```

## Files
- `documents/` – your files
- `ingest.py` – builds the index
- `chat.py` – chat web page
- `.env` – your `OPENAI_API_KEY` (private, git-ignored)
