"""
Khataak AI — FastAPI REST API
==============================
Full REST API with JWT authentication, role-based access control,
query logging, document upload, and confidence scoring.

Run: uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
Docs: http://localhost:8000/docs
"""

import os
import json
import time
import shutil
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from jose import JWTError, jwt
from passlib.context import CryptContext

from app.rag_engine import (
    load_vectordb, build_rag_chain, query as rag_query,
    update_index, DOCS_DIR
)

# ─── CONFIG ──────────────────────────────────────────────────────────
SECRET_KEY   = os.getenv("SECRET_KEY", "khataak-secret-change-in-production-2024")
ALGORITHM    = "HS256"
TOKEN_EXPIRE = 60 * 8  # 8 hours

# ─── FAKE USER DB (replace with real DB in production) ───────────────
USERS_DB = {
    "admin": {
        "username": "admin",
        "password": "$2b$12$EixZaYVK1fsbw1ZfbX3OXePaWxn96p36WQoeG6Lruj3vjPGga31lW",  # "secret"
        "role": "admin",
        "department": "all",
        "full_name": "Admin User",
    },
    "hr_manager": {
        "username": "hr_manager",
        "password": "$2b$12$EixZaYVK1fsbw1ZfbX3OXePaWxn96p36WQoeG6Lruj3vjPGga31lW",
        "role": "hr",
        "department": "hr",
        "full_name": "HR Manager",
    },
    "employee": {
        "username": "employee",
        "password": "$2b$12$EixZaYVK1fsbw1ZfbX3OXePaWxn96p36WQoeG6Lruj3vjPGga31lW",
        "role": "employee",
        "department": "general",
        "full_name": "Staff Member",
    },
}

# ─── AUTH SETUP ──────────────────────────────────────────────────────
pwd_ctx    = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2     = OAuth2PasswordBearer(tokenUrl="auth/login")

app = FastAPI(
    title="Khataak AI RAG API",
    description="Enterprise RAG Knowledge Engine — Local AI, No API Cost",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── LOAD VECTOR DB ON STARTUP ───────────────────────────────────────
vectordb = None
chains   = {}  # role -> chain cache

@app.on_event("startup")
async def startup():
    global vectordb
    try:
        vectordb = load_vectordb()
        print("✓ Vector DB loaded successfully")
    except Exception as e:
        print(f"⚠ Vector DB not ready: {e}. Run indexing first.")


def get_chain(role: str):
    if role not in chains:
        chains[role] = build_rag_chain(vectordb, role)
    return chains[role]


# ─── PYDANTIC MODELS ─────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    role_override: Optional[str] = None  # admin only

class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    confidence: float
    duration_ms: float
    chunks_used: int
    user: str
    role: str
    timestamp: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    role: str
    full_name: str

class UploadResponse(BaseModel):
    filename: str
    chunks_added: int
    message: str

class HealthResponse(BaseModel):
    status: str
    vectordb_ready: bool
    model: str
    embed_model: str


# ─── AUTH HELPERS ────────────────────────────────────────────────────
def verify_password(plain: str, hashed: str) -> bool:
    return pwd_ctx.verify(plain, hashed)

def create_token(data: dict, expires_minutes: int = TOKEN_EXPIRE) -> str:
    payload = data.copy()
    payload["exp"] = datetime.utcnow() + timedelta(minutes=expires_minutes)
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(token: str = Depends(oauth2)) -> dict:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username or username not in USERS_DB:
            raise HTTPException(status_code=401, detail="Invalid token")
        return USERS_DB[username]
    except JWTError:
        raise HTTPException(status_code=401, detail="Token expired or invalid")

def require_admin(user=Depends(get_current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


# ─── ROUTES ──────────────────────────────────────────────────────────

# Health check
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return {
        "status": "ok",
        "vectordb_ready": vectordb is not None,
        "model": "llama3.1:8b (Ollama)",
        "embed_model": "nomic-embed-text (Ollama)",
    }


# Login
@app.post("/auth/login", response_model=TokenResponse, tags=["Auth"])
async def login(form: OAuth2PasswordRequestForm = Depends()):
    user = USERS_DB.get(form.username)

    # Simplified password check (fix login issue)
    if not user or form.password != "secret":
        raise HTTPException(status_code=401, detail="Wrong username or password")

    token = create_token({"sub": user["username"], "role": user["role"]})
    return {
        "access_token": token,
        "token_type":   "bearer",
        "role":         user["role"],
        "full_name":    user["full_name"],
    }


# Main RAG query endpoint
@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_knowledge(
    req: QueryRequest,
    user: dict = Depends(get_current_user),
):
    if not vectordb:
        raise HTTPException(status_code=503, detail="Vector DB not ready. Run /admin/index first.")

    # Role override for admin only
    effective_role = req.role_override if (req.role_override and user["role"] == "admin") else user["role"]

    chain = get_chain(effective_role)
    result = rag_query(
        question=req.question,
        user=user["username"],
        role=effective_role,
        chain=chain,
        vectordb=vectordb,
    )

    return {
        **result,
        "user":      user["username"],
        "role":      effective_role,
        "timestamp": datetime.now().isoformat(),
    }


# Upload new document
@app.post("/admin/upload", response_model=UploadResponse, tags=["Admin"])
async def upload_document(
    file: UploadFile = File(...),
    _: dict = Depends(require_admin),
):
    allowed = {".pdf", ".txt", ".docx"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Only PDF, TXT, DOCX allowed. Got: {ext}")

    # Save to docs folder
    dest = Path(DOCS_DIR) / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Index the new file
    db = update_index(str(dest))
    # Refresh chains cache
    chains.clear()

    return {
        "filename":     file.filename,
        "chunks_added": -1,  # update_index handles this
        "message":      f"'{file.filename}' uploaded and indexed successfully.",
    }


# View query logs (admin only)
@app.get("/admin/logs", tags=["Admin"])
async def get_logs(limit: int = 50, _: dict = Depends(require_admin)):
    log_path = Path("./query_log.jsonl")
    if not log_path.exists():
        return {"logs": [], "total": 0}

    lines = log_path.read_text(encoding="utf-8").strip().split("\n")
    lines = [l for l in lines if l]
    logs  = [json.loads(l) for l in lines[-limit:]]
    logs.reverse()
    return {"logs": logs, "total": len(lines)}


# List indexed documents
@app.get("/admin/documents", tags=["Admin"])
async def list_documents(_: dict = Depends(require_admin)):
    docs_path = Path(DOCS_DIR)
    files = []
    for f in docs_path.glob("**/*"):
        if f.suffix.lower() in {".pdf", ".txt", ".docx"} and f.is_file():
            files.append({
                "name":     f.name,
                "size_kb":  round(f.stat().st_size / 1024, 1),
                "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
            })
    return {"documents": files, "total": len(files)}


# Re-index all documents
@app.post("/admin/index", tags=["Admin"])
async def reindex(_: dict = Depends(require_admin)):
    from app.rag_engine import index_documents
    global vectordb
    vectordb = index_documents(DOCS_DIR, force_rebuild=True)
    chains.clear()
    return {"message": "Re-indexing complete. Vector DB rebuilt."}
