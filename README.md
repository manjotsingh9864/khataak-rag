# 🧠 Khataak AI — RAG Knowledge Engine

> **100% Local · Free · No API Cost · Private & Secure**
> Powered by Ollama · Llama 3.1 · ChromaDB · FastAPI · Streamlit

---

## What This Does

Khataak AI lets your team ask questions in plain English and get accurate answers
**from your own company documents** — policies, manuals, SOPs, HR guides — instantly.

- No data leaves your server
- No ChatGPT / OpenAI API fees
- Role-based access (Admin / HR / Finance / Employee)
- Source citations on every answer
- Confidence scoring
- Full query audit log

---

## Folder Structure

```
khataak_rag/
├── app/
│   ├── rag_engine.py   ← Core RAG logic (index + query)
│   ├── api.py          ← FastAPI REST API with JWT auth
│   └── ui.py           ← Streamlit chat interface
├── docs/               ← PUT YOUR DOCUMENTS HERE (PDF, TXT, DOCX)
├── requirements.txt
└── README.md
```

---

## Step 1 — Install Ollama (Free Local AI)

```bash
# Linux / Mac
curl -fsSL https://ollama.ai/install.sh | sh

# Pull the models (one-time download)
ollama pull llama3.1:8b        # ~5 GB — main LLM
ollama pull nomic-embed-text   # ~270 MB — embedding model

# Verify Ollama is running
ollama list
```

**Windows:** Download from https://ollama.ai and run the installer.

---

## Step 2 — Install Python Dependencies

```bash
cd khataak_rag
pip install -r requirements.txt --break-system-packages
```

---

## Step 3 — Add Your Documents

Copy your company files into the `docs/` folder:

```bash
docs/
├── HR_Policy_2024.pdf
├── Employee_Handbook.pdf
├── IT_Guidelines.txt
├── Finance_Policy.docx
└── ...
```

Supported formats: **PDF, TXT, DOCX**

---

## Step 4 — Index Documents (One-Time Setup)

```bash
cd khataak_rag
python -m app.rag_engine
```

This will:
1. Load all documents from `docs/`
2. Split into 500-token chunks
3. Generate embeddings (via `nomic-embed-text`)
4. Store in ChromaDB at `./khataak_vectordb/`

**First run takes 2–5 minutes** depending on how many documents you have.
After that, loading is instant.

---

## Step 5 — Start the API Server

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

API will be live at:
- `http://localhost:8000` — API root
- `http://localhost:8000/docs` — Interactive Swagger UI

---

## Step 6 — Start the Chat UI

```bash
# In a new terminal
streamlit run app/ui.py
```

Open: **http://localhost:8501**

Login with:
| Username     | Password | Role     | Access              |
|--------------|----------|----------|---------------------|
| `admin`      | `secret` | Admin    | All documents       |
| `hr_manager` | `secret` | HR       | HR docs + public    |
| `employee`   | `secret` | Employee | Public docs only    |

---

## API Usage (Direct)

### Login
```bash
curl -X POST http://localhost:8000/auth/login \
  -d "username=admin&password=secret"
```

### Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is our leave policy?"}'
```

Response:
```json
{
  "answer": "Employees are entitled to 18 days of paid annual leave...",
  "sources": ["HR_Policy_2024.pdf (p.12)", "Employee_Handbook.pdf (p.7)"],
  "confidence": 87.0,
  "duration_ms": 1240.5,
  "chunks_used": 4,
  "user": "admin",
  "role": "admin",
  "timestamp": "2026-05-05T10:30:00"
}
```

### Upload New Document (Admin)
```bash
curl -X POST http://localhost:8000/admin/upload \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -F "file=@new_policy.pdf"
```

### View Query Logs (Admin)
```bash
curl http://localhost:8000/admin/logs \
  -H "Authorization: Bearer YOUR_TOKEN"
```

---

## Changing the LLM Model

Edit `app/rag_engine.py` line 18:

```python
LLM_MODEL = "llama3.1:8b"    # Best quality
LLM_MODEL = "mistral:7b"     # Faster, less RAM
LLM_MODEL = "qwen2.5:7b"     # Hindi/Punjabi support
LLM_MODEL = "phi3:mini"      # CPU only, very fast
```

Then restart the API.

---

## Hardware Requirements

| Model          | RAM Needed | GPU       |
|----------------|------------|-----------|
| phi3:mini      | 4 GB       | CPU only  |
| mistral:7b     | 8 GB       | Optional  |
| llama3.1:8b    | 10 GB      | Recommended|
| qwen2.5:7b     | 8 GB       | Optional  |

---

## Adding Role-Based Document Access

Tag documents when indexing by adding metadata:

```python
doc.metadata["department"] = "hr"      # HR only
doc.metadata["department"] = "finance" # Finance only
doc.metadata["department"] = "public"  # Everyone
```

The API automatically filters by role on every query.

---

## Production Deployment

1. Set a strong `SECRET_KEY` in environment variables
2. Replace the fake `USERS_DB` with a real database (PostgreSQL + SQLAlchemy)
3. Use HTTPS with nginx reverse proxy
4. Run with `gunicorn` instead of `uvicorn` for production

```bash
SECRET_KEY=your-super-secret-key uvicorn app.api:app --workers 4
```

---

## Tech Stack

| Component     | Tool                    | Cost     |
|---------------|-------------------------|----------|
| LLM           | Ollama + Llama 3.1 8B   | FREE     |
| Embeddings    | nomic-embed-text        | FREE     |
| Vector DB     | ChromaDB                | FREE     |
| RAG Framework | LangChain               | FREE     |
| API           | FastAPI + JWT           | FREE     |
| UI            | Streamlit               | FREE     |
| Document Load | PyPDF + Docx2txt        | FREE     |

**Total monthly cost: ₹0**

---

Built for Khataak AI · 32-Month Roadmap · Local AI · No Limits
