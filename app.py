"""
Production-Grade GenAI Chat Assistant with RAG
Using Ollama for local LLM + Embeddings (no API key required)
Supports: docs.json + file upload (TXT, PDF, DOCX)
"""

import json
import logging
import os
import time
import uuid

import numpy as np
import requests
from flask import Flask, jsonify, render_template, request

# ─── Config ───────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL      = "http://localhost:11434"
EMBED_MODEL          = "nomic-embed-text"
LLM_MODEL            = "llama3.2"
SIMILARITY_THRESHOLD = 0.3
TOP_K                = 3
MAX_HISTORY          = 5
CHUNK_SIZE           = 400
UPLOAD_FOLDER        = "uploads"
ALLOWED_EXTENSIONS   = {"txt", "pdf", "docx"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

# ─── In-memory stores ─────────────────────────────────────────────────────────
vector_store: list[dict] = []
sessions:     dict[str, list] = {}
uploaded_docs: list[str] = []


# ─── File Type Check ──────────────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ─── Text Extractors ──────────────────────────────────────────────────────────
def extract_text_from_txt(path: str) -> str:
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text_from_pdf(path: str) -> str:
    try:
        import pypdf
        text = ""
        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
        return text
    except ImportError:
        log.error("pypdf not installed. Run: pip install pypdf")
        return ""
    except Exception as e:
        log.error("PDF extraction error: %s", e)
        return ""


def extract_text_from_docx(path: str) -> str:
    try:
        import docx
        doc = docx.Document(path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except ImportError:
        log.error("python-docx not installed. Run: pip install python-docx")
        return ""
    except Exception as e:
        log.error("DOCX extraction error: %s", e)
        return ""


def extract_text(path: str, filename: str) -> str:
    ext = filename.rsplit(".", 1)[1].lower()
    if ext == "txt":
        return extract_text_from_txt(path)
    elif ext == "pdf":
        return extract_text_from_pdf(path)
    elif ext == "docx":
        return extract_text_from_docx(path)
    return ""


# ─── Document Chunking ────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    words = text.split()
    chunks, current, count = [], [], 0
    for word in words:
        current.append(word)
        count += len(word) + 1
        if count >= chunk_size:
            chunks.append(" ".join(current))
            overlap = max(1, len(current) // 5)
            current = current[-overlap:]
            count = sum(len(w) + 1 for w in current)
    if current:
        chunks.append(" ".join(current))
    return chunks or [text]


# ─── Embedding via Ollama ─────────────────────────────────────────────────────
def get_embedding(text: str) -> np.ndarray | None:
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": text},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if "embeddings" in data:
            return np.array(data["embeddings"][0], dtype=np.float32)
        return np.array(data["embedding"], dtype=np.float32)
    except requests.exceptions.ConnectionError:
        log.error("Cannot connect to Ollama.")
        return None
    except Exception as e:
        log.error("Embedding error: %s", e)
        return None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


# ─── Index a document into vector store ───────────────────────────────────────
def index_document(title: str, content: str) -> int:
    chunks = chunk_text(content)
    added = 0
    for i, chunk in enumerate(chunks):
        log.info("  Embedding '%s' chunk %d/%d ...", title, i + 1, len(chunks))
        embedding = get_embedding(chunk)
        if embedding is None:
            log.warning("  Skipped chunk (embedding failed).")
            continue
        vector_store.append({
            "title":     title,
            "chunk":     chunk,
            "embedding": embedding,
            "chunk_id":  f"{title}_{i}",
        })
        added += 1
    return added


# ─── Build Vector Store from docs.json ───────────────────────────────────────
def build_vector_store():
    global vector_store
    log.info("Loading knowledge base from docs.json ...")
    try:
        with open("docs.json", encoding="utf-8") as f:
            documents = json.load(f)
    except FileNotFoundError:
        log.warning("docs.json not found - starting with empty knowledge base.")
        return True

    vector_store = []
    total = 0
    for doc in documents:
        total += index_document(doc["title"], doc["content"])

    log.info("Vector store built: %d chunks indexed.", total)
    return True


# ─── Similarity Search ────────────────────────────────────────────────────────
def retrieve_top_k(query: str, k: int = TOP_K) -> list[dict]:
    query_embedding = get_embedding(query)
    if query_embedding is None:
        return []

    scored = [{**item, "score": cosine_similarity(query_embedding, item["embedding"])}
              for item in vector_store]
    scored.sort(key=lambda x: x["score"], reverse=True)
    top = [s for s in scored[:k] if s["score"] >= SIMILARITY_THRESHOLD]

    log.info("Retrieved %d chunks. Top score: %.4f",
             len(top), scored[0]["score"] if scored else 0)
    return top


# ─── LLM Call ────────────────────────────────────────────────────────────────
def call_llm(prompt: str) -> tuple[str, int]:
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model":   LLM_MODEL,
                "prompt":  prompt,
                "stream":  False,
                "options": {"temperature": 0.2, "num_predict": 512},
            },
            timeout=120,
        )
        resp.raise_for_status()
        data  = resp.json()
        reply = data.get("response", "").strip()
        return reply, data.get("eval_count", len(reply.split()))
    except requests.exceptions.ConnectionError:
        return "Cannot connect to Ollama. Please run: ollama serve", 0
    except requests.exceptions.Timeout:
        return "The model took too long. Try a shorter question.", 0
    except Exception as e:
        log.error("LLM error: %s", e)
        return f"LLM error: {str(e)}", 0


# ─── Prompt Builder ──────────────────────────────────────────────────────────
def build_prompt(context_chunks: list[dict], history: list[dict], user_message: str) -> str:
    system = (
        "You are a helpful, accurate assistant. "
        "Answer ONLY using the provided context. "
        "If the context does not contain the answer, say so clearly. "
        "Do not invent information."
    )
    context_text = "\n\n".join(
        f"[Source: {c['title']}]\n{c['chunk']}" for c in context_chunks
    ) if context_chunks else "No relevant documents found."

    history_text = "".join(
        f"User: {t['user']}\nAssistant: {t['assistant']}\n"
        for t in history[-MAX_HISTORY:]
    )
    return (
        f"{system}\n\n"
        f"=== RELEVANT CONTEXT ===\n{context_text}\n\n"
        f"=== CONVERSATION HISTORY ===\n{history_text}"
        f"User: {user_message}\nAssistant:"
    )


# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use TXT, PDF, or DOCX"}), 400

    filename  = file.filename
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)
    log.info("File uploaded: %s", filename)

    text = extract_text(save_path, filename)
    if not text.strip():
        return jsonify({"error": "Could not extract text from file. Is it readable?"}), 422

    title  = os.path.splitext(filename)[0]
    chunks = index_document(title, text)
    uploaded_docs.append(filename)

    log.info("Indexed '%s': %d chunks added. Total: %d", title, chunks, len(vector_store))
    return jsonify({
        "message":     f"'{filename}' uploaded and indexed successfully!",
        "chunksAdded":  chunks,
        "totalChunks":  len(vector_store),
        "filename":     filename,
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True)
    if not data or not data.get("message", "").strip():
        return jsonify({"error": "message is required"}), 400

    session_id   = data.get("sessionId") or str(uuid.uuid4())
    user_message = data["message"].strip()

    if not vector_store:
        return jsonify({
            "reply": "No documents indexed yet. Please upload a document first.",
            "sessionId": session_id
        }), 503

    chunks = retrieve_top_k(user_message)

    if not chunks:
        return jsonify({
            "reply":           "I couldn't find relevant information in the uploaded documents. Try rephrasing your question.",
            "tokensUsed":      0,
            "retrievedChunks": 0,
            "sessionId":       session_id,
        })

    history = sessions.get(session_id, [])
    prompt  = build_prompt(chunks, history, user_message)

    t0 = time.time()
    reply, tokens = call_llm(prompt)
    elapsed = round(time.time() - t0, 2)

    history.append({"user": user_message, "assistant": reply})
    sessions[session_id] = history[-MAX_HISTORY:]

    log.info("Session=%s | chunks=%d | tokens=%d | %.2fs", session_id, len(chunks), tokens, elapsed)

    return jsonify({
        "reply":           reply,
        "tokensUsed":      tokens,
        "retrievedChunks": len(chunks),
        "sources":         list({c["title"] for c in chunks}),
        "sessionId":       session_id,
        "elapsedSeconds":  elapsed,
    })


@app.route("/api/status", methods=["GET"])
def status():
    ollama_ok = False
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        ollama_ok = r.status_code == 200
    except Exception:
        pass
    return jsonify({
        "ollamaConnected":  ollama_ok,
        "vectorStoreReady": len(vector_store) > 0,
        "chunksIndexed":    len(vector_store),
        "uploadedDocs":     uploaded_docs,
        "llmModel":         LLM_MODEL,
        "embedModel":       EMBED_MODEL,
    })


@app.route("/api/reset", methods=["POST"])
def reset_session():
    data = request.get_json(silent=True) or {}
    sid  = data.get("sessionId", "")
    if sid in sessions:
        del sessions[sid]
    return jsonify({"status": "ok", "sessionId": sid})


# ─── Startup ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  GenAI RAG Chat Assistant — Powered by Ollama (Local)")
    print("=" * 60)
    print(f"  LLM Model   : {LLM_MODEL}")
    print(f"  Embed Model : {EMBED_MODEL}")
    print(f"  Upload Dir  : {UPLOAD_FOLDER}/")
    print(f"  Supported   : TXT, PDF, DOCX")
    print("=" * 60 + "\n")

    build_vector_store()

    app.run(debug=False, host="0.0.0.0", port=5000)
