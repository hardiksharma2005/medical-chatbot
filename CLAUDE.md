# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies (editable install makes `src/` importable)
pip install -r requirements.txt
pip install -e .

# Build the FAISS index from PDFs in data/
python store_index.py

# Run the Flask app
python app.py
# → http://localhost:8080

# Docker
docker build -t medibot .
docker run -p 8080:8080 --env-file .env medibot
```

There are no tests or linters configured.

## Architecture

This is a **fully local RAG chatbot** — no external API calls. The two runtime dependencies are:
- **Ollama** serving `llama3.2` (LLM) — expected at `OLLAMA_BASE_URL` (default `localhost:11434`; `host.docker.internal:11434` inside Docker)
- **FAISS index** on disk at `faiss_index/` — must be pre-built via `store_index.py` before `app.py` starts

### Request flow

```
POST /get (user message)
  → FAISS retriever (top-3 chunks, all-MiniLM-L6-v2 embeddings)
  → LangChain RAG chain: {context, input} → ChatPromptTemplate → OllamaLLM → StrOutputParser
  → plain-text response to browser
```

The RAG chain is assembled at **module load time** in `app.py` (not per-request). If Ollama is unreachable or the FAISS index is missing, the app crashes on startup, not on the first request.

### Key files

| File | Role |
|------|------|
| `app.py` | Flask app; assembles FAISS retriever + LangChain chain at startup |
| `store_index.py` | One-shot index builder: load PDFs → chunk → embed → save FAISS |
| `src/helper.py` | Three functions: `load_pdf`, `text_split`, `download_hugging_face_embeddings` |
| `src/prompt.py` | Single `system_prompt` string — context-only constraint, no hallucination |

### Index build vs. runtime

`store_index.py` and `app.py` both call `download_hugging_face_embeddings()` independently — the HuggingFace model cache (`~/.cache/huggingface/`) must be warm (or internet available) for first run of each. The FAISS index is saved as two files: `faiss_index/index.faiss` and `faiss_index/index.pkl`.

### Environment variables (`.env`)

| Variable | Default | Notes |
|----------|---------|-------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Use `http://host.docker.internal:11434` in Docker |
| `MODEL_NAME` | `llama3.2` | Any model pulled in Ollama |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Defined in `.env` but not yet used in code — embedding model is hardcoded to `all-MiniLM-L6-v2` in `src/helper.py` |
| `FLASK_ENV` | — | Set to `production` to disable debug mode |
