# 🧠 RAG Chat Assistant — Powered by Ollama (100% Local, No API Key)

A production-grade GenAI Chat Assistant using Retrieval-Augmented Generation (RAG).
Runs entirely on your local machine with **Ollama** — no OpenAI key, no cloud, no cost.

---

## 🏗 Architecture

```
User Query
    │
    ▼
[Flask Backend /api/chat]
    │
    ├─► Embed query with nomic-embed-text (Ollama)
    │
    ├─► Cosine similarity search over in-memory vector store
    │       └─ Returns top-3 chunks above threshold 0.30
    │
    ├─► Build structured prompt:
    │       [System] + [Context chunks] + [History] + [User query]
    │
    └─► Send to Llama 3.2 (Ollama) → stream response
            │
            ▼
    Return reply + sources + tokens to frontend
```

---

## ⚡ Quick Start (Step-by-Step)

### Step 1 — Install Ollama

Go to https://ollama.com/download and install for your OS.

**macOS / Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:** Download the `.exe` installer from https://ollama.com/download

---

### Step 2 — Pull the Required Models

Open a terminal and run:

```bash
# Pull the LLM (chat model)
ollama pull llama3.2

# Pull the embedding model
ollama pull nomic-embed-text
```

> ⚠️ llama3.2 is ~2GB. Make sure you have space + a stable connection.
> 
> Alternatives if your machine is slow:
> - Smaller LLM: `ollama pull llama3.2:1b` (then change LLM_MODEL in app.py)
> - Or use `mistral` or `phi3`

---

### Step 3 — Start Ollama Server

In a terminal, run:
```bash
ollama serve
```
Keep this terminal open. Ollama listens on http://localhost:11434

---

### Step 4 — Set Up the Project

Open a **new terminal** and run:

```bash
# Clone / navigate to project folder
cd genai-chat-assistant

# Create virtual environment
python -m venv venv

# Activate it
# macOS/Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# Install dependencies
pip install flask numpy requests
```

---

### Step 5 — Run the Application

```bash
python app.py
```

You'll see:
```
============================================================
  GenAI RAG Chat Assistant — Powered by Ollama (Local)
============================================================
  LLM Model   : llama3.2
  Embed Model : nomic-embed-text
  Ollama URL  : http://localhost:11434
============================================================
Loading knowledge base from docs.json …
  Embedding 'Reset Password' chunk 1/1 …
  Embedding 'Account Creation' chunk 1/1 …
  ...
Vector store built: 12 chunks indexed.
```

---

### Step 6 — Open the App

Visit: **http://localhost:5000**

---

## 📁 Project Structure

```
genai-chat-assistant/
├── app.py              # Flask backend + RAG engine
├── docs.json           # 10-document knowledge base
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── templates/
    └── index.html      # Full chat UI (HTML/CSS/JS, single file)
```

---

## 🔌 API Reference

### POST /api/chat
```json
Request:  { "sessionId": "abc123", "message": "How do I reset my password?" }
Response: {
  "reply": "Users can reset their password from Settings > Security...",
  "tokensUsed": 87,
  "retrievedChunks": 3,
  "sources": ["Reset Password", "Troubleshooting Login Issues"],
  "sessionId": "abc123",
  "elapsedSeconds": 2.4
}
```

### GET /api/status
Returns Ollama connection status + vector store stats.

### POST /api/reset
```json
{ "sessionId": "abc123" }
```
Clears conversation history for the session.

---

## 🔧 Configuration (app.py top section)

| Variable | Default | Description |
|---|---|---|
| `LLM_MODEL` | `llama3.2` | Chat model name in Ollama |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `SIMILARITY_THRESHOLD` | `0.3` | Min cosine score to use a chunk |
| `TOP_K` | `3` | Number of chunks to retrieve |
| `MAX_HISTORY` | `5` | Conversation turns kept in memory |
| `CHUNK_SIZE` | `400` | Characters per document chunk |

---

## 🐢 Slow Machine? Use a Smaller Model

Edit `app.py` line 14:
```python
LLM_MODEL = "llama3.2:1b"   # Much faster, slightly less capable
```
Then: `ollama pull llama3.2:1b`

---

## 🧩 RAG Workflow Explained

1. **Indexing (startup):** Each doc in `docs.json` is chunked into ~400-char pieces, embedded via `nomic-embed-text`, and stored as numpy vectors in memory.

2. **Query time:**
   - User query is embedded with the same model
   - Cosine similarity is computed against all stored vectors
   - Top-3 chunks above threshold 0.30 are selected
   - If no chunk passes threshold → safe fallback response returned

3. **Prompt construction:**
   ```
   [System instruction]
   === RELEVANT CONTEXT ===
   [Source: Title]\nChunk text...
   === CONVERSATION HISTORY ===
   User: ...  Assistant: ...
   User: <current question>
   Assistant:
   ```

4. **LLM generates** a grounded response using only the retrieved context.

---

## ❓ Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot connect to Ollama` | Run `ollama serve` in a terminal |
| `Model not found` | Run `ollama pull llama3.2` |
| Response very slow | Use `llama3.2:1b` or `phi3` |
| `Vector store empty` | Check Ollama is running during startup |
| Port 5000 in use | Run `python app.py` with `--port 5001` or change in app.py |
