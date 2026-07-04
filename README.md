# MediBot — End-to-End Medical Chatbot (RAG + Groq + FAISS)

A medical chatbot powered by Retrieval-Augmented Generation (RAG). Retrieval and embeddings run locally; the LLM runs in the cloud via the free Groq API.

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
 ChatGroq (llama-3.3-70b-versatile)  ──── cloud inference via Groq API
     │
     ▼
 Answer → Browser UI
```

**Stack:**
- **LLM:** Groq (`llama-3.3-70b-versatile`) — cloud-hosted, free tier
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace
- **Vector Store:** FAISS (CPU) — saved/loaded from disk
- **Framework:** LangChain + Flask
- **UI:** Vanilla HTML/CSS/JS

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.10+ | |
| [Groq API key](https://console.groq.com/keys) | — | Free to create |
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

### 5. Set your Groq API key

Edit `.env` and set `GROQ_API_KEY` to a key from [console.groq.com/keys](https://console.groq.com/keys).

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

# Run
docker run -p 8080:8080 --env-file .env medibot
```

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
