# MediBot — End-to-End Medical Chatbot (RAG + Ollama + FAISS)

A fully local, privacy-first medical chatbot powered by Retrieval-Augmented Generation (RAG). It runs entirely on your machine — no API keys, no cloud costs.

---

## Architecture Overview

```
User Question
     │
     ▼
 Flask App (app.py)
     │
     ▼
 FAISS Retriever  ──────────► Medical PDF Knowledge Base
     │                         (chunked + embedded via
     │                          sentence-transformers)
     ▼
 LangChain RAG Chain
     │
     ▼
 ChatOllama (llama3.2)  ──── runs locally via Ollama
     │
     ▼
 Answer → Browser UI
```

**Stack:**
- **LLM:** Ollama (`llama3.2`) — runs fully locally
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace
- **Vector Store:** FAISS (CPU) — saved/loaded from disk
- **Framework:** LangChain + Flask
- **UI:** Vanilla HTML/CSS/JS

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.10+ | |
| [Ollama](https://ollama.com) | Latest | Must be running locally |
| Docker | Latest | Optional — for containerized run |

---

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd medical-chatbot
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### 4. Configure environment variables

```bash
copy .env.example .env   # Windows
# or
cp .env.example .env     # macOS/Linux
```

Edit `.env` if needed (defaults work out of the box).

### 5. Pull the Ollama model

```bash
ollama pull llama3.2
```

Make sure Ollama is running (`ollama serve` or start the Ollama desktop app).

---

## Building the Knowledge Base

1. **Add your medical PDFs** to the `data/` folder.
2. **Run the indexer:**

```bash
python store_index.py
```

This will:
- Load all PDFs from `data/`
- Split them into 500-token chunks
- Generate embeddings (downloads model on first run ~90 MB)
- Save the FAISS index to `faiss_index/`

---

## Running the Chatbot

```bash
python app.py
```

Open your browser at **http://localhost:8080**

---

## Docker (Optional)

```bash
# Build
docker build -t medibot .

# Run (Ollama must be accessible from the container)
docker run -p 8080:8080 --env-file .env medibot
```

> On Windows/macOS with Docker Desktop, set `OLLAMA_BASE_URL=http://host.docker.internal:11434` in your `.env`.

---

## How to Use

1. Type a medical question in the input box (e.g., *"What are the symptoms of diabetes?"*)
2. Press **Enter** or click **Send**
3. MediBot retrieves relevant passages from your PDF knowledge base and generates a grounded answer
4. If the answer isn't in the knowledge base, MediBot will say so — it never makes up information

---

## Project Structure

```
medical-chatbot/
├── app.py               # Flask app + RAG chain setup
├── store_index.py       # One-time script to build FAISS index
├── requirements.txt
├── setup.py
├── Dockerfile
├── .env.example
├── .gitignore
├── README.md
├── data/                # Drop your medical PDFs here
│   └── .gitkeep
├── research/
│   └── trials.ipynb     # Jupyter notebook for experimentation
├── src/
│   ├── __init__.py
│   ├── helper.py        # PDF loading, chunking, embeddings
│   └── prompt.py        # System prompt template
├── static/
│   └── style.css        # Chat UI styles
└── templates/
    └── chat.html        # Chat UI template
```

---

## Notes

- The FAISS index is excluded from git (see `.gitignore`). Re-run `store_index.py` after adding new PDFs.
- The `sentence-transformers/all-MiniLM-L6-v2` model (~90 MB) is downloaded automatically on first run and cached by HuggingFace.
- For better medical answers, use larger/specialized PDFs such as medical textbooks, clinical guidelines, or drug reference manuals.

---

## Disclaimer

> MediBot is for **informational purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.
