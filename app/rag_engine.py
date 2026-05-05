"""
Khataak AI RAG Engine
=====================
Complete RAG system using Ollama (free, local, no API key needed).
Models: llama3.1:8b (LLM) + nomic-embed-text (embeddings)
Vector DB: ChromaDB (local, persistent)
"""

import os
import time
import json
import hashlib
from pathlib import Path
from typing import Optional
from datetime import datetime

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    DirectoryLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document


# ─── CONFIG ──────────────────────────────────────────────────────────
OLLAMA_BASE_URL  = "http://localhost:11434"
LLM_MODEL        = "llama3.1:8b"       # Change to mistral:7b or qwen2.5:7b if needed
EMBED_MODEL      = "nomic-embed-text"  # Free embedding model via Ollama
CHROMA_DIR       = "./khataak_vectordb"
DOCS_DIR         = "./docs"
CHUNK_SIZE       = 500
CHUNK_OVERLAP    = 50
TOP_K_RESULTS    = 4
LOG_FILE         = "./query_log.jsonl"


# ─── PROMPT TEMPLATE ─────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are Khataak AI, a smart knowledge assistant for company documents.
Use ONLY the context below to answer. If the answer is not in the context, say:
"I could not find this information in the company documents."

Always end your answer with: Source: [mention the document name from context]

Context:
{context}

Question: {question}

Answer:"""
)


# ─── DOCUMENT LOADER ─────────────────────────────────────────────────
def load_documents(docs_dir: str = DOCS_DIR) -> list[Document]:
    """Load PDF, TXT, and DOCX files from the docs folder."""
    docs_path = Path(docs_dir)
    docs_path.mkdir(exist_ok=True)

    all_docs = []
    loaders = {
        "**/*.pdf":  PyPDFLoader,
        "**/*.txt":  TextLoader,
        "**/*.docx": Docx2txtLoader,
    }

    for pattern, LoaderClass in loaders.items():
        for file_path in docs_path.glob(pattern):
            try:
                loader = LoaderClass(str(file_path))
                docs = loader.load()
                # Tag each doc with filename metadata
                for doc in docs:
                    doc.metadata["source_file"] = file_path.name
                    doc.metadata["file_type"]   = file_path.suffix
                    doc.metadata["loaded_at"]   = datetime.now().isoformat()
                all_docs.extend(docs)
                print(f"  ✓ Loaded: {file_path.name} ({len(docs)} pages/sections)")
            except Exception as e:
                print(f"  ✗ Failed to load {file_path.name}: {e}")

    print(f"\nTotal documents loaded: {len(all_docs)}")
    return all_docs


# ─── CHUNKER ─────────────────────────────────────────────────────────
def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Total chunks created: {len(chunks)}")
    return chunks


# ─── VECTOR DATABASE ─────────────────────────────────────────────────
def build_vectordb(chunks: list[Document]) -> Chroma:
    """Generate embeddings and store in ChromaDB."""
    print("\nGenerating embeddings (this takes a few minutes first time)...")
    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name="khataak_docs",
    )
    print(f"Vector DB created at: {CHROMA_DIR}")
    return vectordb


def load_vectordb() -> Chroma:
    """Load existing ChromaDB without re-indexing."""
    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name="khataak_docs",
    )


# ─── RAG CHAIN ───────────────────────────────────────────────────────
def build_rag_chain(vectordb: Chroma, role: str = "employee") -> RetrievalQA:
    """
    Build the RAG chain with role-based filtering.
    Roles: admin (all docs) | hr | finance | it | employee (public only)
    """
    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,           # Deterministic answers (no hallucination)
    )

    # Role-based retriever filter
    search_kwargs = {"k": TOP_K_RESULTS}
    if role != "admin":
        search_kwargs["filter"] = {
            "$or": [
                {"department": role},
                {"department": "public"},
            ]
        }

    retriever = vectordb.as_retriever(search_kwargs=search_kwargs)

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    return chain


# ─── CONFIDENCE SCORE ────────────────────────────────────────────────
def compute_confidence(source_docs: list[Document]) -> float:
    """
    Estimate confidence based on how many chunks were retrieved.
    Returns a 0-100 score.
    """
    if not source_docs:
        return 0.0
    # More unique sources = higher confidence
    unique_sources = len(set(d.metadata.get("source_file", "") for d in source_docs))
    base = min(len(source_docs) * 20, 80)
    bonus = unique_sources * 5
    return min(base + bonus, 98.0)


# ─── QUERY LOGGER ────────────────────────────────────────────────────
def log_query(user: str, role: str, question: str, answer: str,
              sources: list, confidence: float, duration_ms: float):
    """Append every query to a JSONL log file for audit trail."""
    entry = {
        "timestamp":   datetime.now().isoformat(),
        "user":        user,
        "role":        role,
        "question":    question,
        "answer":      answer[:500],       # truncate for log
        "sources":     sources,
        "confidence":  round(confidence, 1),
        "duration_ms": round(duration_ms, 1),
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ─── MAIN QUERY FUNCTION ─────────────────────────────────────────────
def query(
    question: str,
    user: str = "anonymous",
    role: str = "employee",
    chain: Optional[RetrievalQA] = None,
    vectordb: Optional[Chroma] = None,
) -> dict:
    """
    Run a RAG query. Returns answer, sources, and confidence score.

    Args:
        question: The user's question
        user:     Username for logging
        role:     User role for access control (admin/hr/finance/it/employee)
        chain:    Pre-built chain (optional, will build if not provided)
        vectordb: Pre-loaded vector DB (optional)

    Returns:
        dict with keys: answer, sources, confidence, duration_ms
    """
    if vectordb is None:
        vectordb = load_vectordb()
    if chain is None:
        chain = build_rag_chain(vectordb, role)

    start = time.time()
    result = chain.invoke({"query": question})
    duration_ms = (time.time() - start) * 1000

    answer       = result.get("result", "No answer generated.")
    source_docs  = result.get("source_documents", [])

    # Extract unique source citations
    sources = list({
        f"{d.metadata.get('source_file', 'Unknown')} (p.{d.metadata.get('page', '?')})"
        for d in source_docs
    })

    confidence = compute_confidence(source_docs)

    # Log the query
    log_query(user, role, question, answer, sources, confidence, duration_ms)

    return {
        "answer":      answer,
        "sources":     sources,
        "confidence":  confidence,
        "duration_ms": round(duration_ms, 1),
        "chunks_used": len(source_docs),
    }


# ─── INDEXER ─────────────────────────────────────────────────────────
def index_documents(docs_dir: str = DOCS_DIR, force_rebuild: bool = False):
    """
    Full indexing pipeline:
    1. Load docs → 2. Chunk → 3. Embed → 4. Store in ChromaDB
    """
    if Path(CHROMA_DIR).exists() and not force_rebuild:
        print(f"Vector DB already exists at {CHROMA_DIR}.")
        print("Use force_rebuild=True to re-index, or add new docs and call update_index().")
        return load_vectordb()

    print("=" * 50)
    print("KHATAAK AI — Indexing Documents")
    print("=" * 50)

    docs   = load_documents(docs_dir)
    if not docs:
        print("\nNo documents found! Add PDFs/TXTs/DOCXs to the ./docs folder.")
        return None

    chunks = chunk_documents(docs)
    db     = build_vectordb(chunks)

    print("\n✓ Indexing complete! Ready to query.")
    return db


def update_index(new_file_path: str):
    """Add a single new document to the existing vector DB without full rebuild."""
    path = Path(new_file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {new_file_path}")

    # Load the new file
    ext = path.suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
    elif ext == ".txt":
        loader = TextLoader(str(path))
    elif ext == ".docx":
        loader = Docx2txtLoader(str(path))
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    docs = loader.load()
    for doc in docs:
        doc.metadata["source_file"] = path.name
        doc.metadata["loaded_at"]   = datetime.now().isoformat()

    chunks = chunk_documents(docs)

    # Add to existing DB
    db = load_vectordb()
    db.add_documents(chunks)
    print(f"✓ Added {len(chunks)} chunks from {path.name} to vector DB.")
    return db


# ─── CLI DEMO ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    print("=" * 55)
    print("  KHATAAK AI — RAG Knowledge Engine")
    print("  Local AI | No API Cost | Private & Secure")
    print("=" * 55)

    # Check if docs exist, create sample if not
    docs_dir = Path(DOCS_DIR)
    docs_dir.mkdir(exist_ok=True)

    sample = docs_dir / "sample_policy.txt"
    if not any(docs_dir.iterdir()):
        sample.write_text("""KHATAAK COMPANY — HR POLICY DOCUMENT

LEAVE POLICY
Employees are entitled to 18 days of paid annual leave per calendar year.
Leave accrues at 1.5 days per month. Leave must be applied 3 days in advance
via the HR portal. Maximum carry-forward is 10 days. Sick leave is 8 days
separate from annual leave and requires a medical certificate after 2 days.

EXPENSE POLICY
All business expenses must be submitted within 30 days. Receipts required
for amounts above Rs. 500. Manager approval needed for amounts above Rs. 5000.
Reimbursements are processed in the next payroll cycle.

IT SUPPORT POLICY
Raise IT tickets via helpdesk.khataak.in or email it@khataak.in.
Priority 1 (system down): response within 1 hour.
Priority 2 (partial issue): response within 4 hours.
Priority 3 (general): response within 1 business day.

DATA PRIVACY POLICY
All customer data is confidential. Do not share data with third parties
without written approval. Data breaches must be reported to the DPO within
24 hours. Annual GDPR/privacy training is mandatory for all employees.
""", encoding="utf-8")
        print(f"\nSample policy file created at: {sample}")

    # Index documents
    db = index_documents(DOCS_DIR)
    if not db:
        sys.exit(1)

    # Interactive query loop
    print("\nType your question (or 'quit' to exit):\n")
    chain = build_rag_chain(db, role="admin")

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue

        print("\nKhataak AI: Searching documents...\n")
        result = query(q, user="demo_user", role="admin", chain=chain, vectordb=db)

        print(f"Answer:\n{result['answer']}")
        print(f"\nSources: {', '.join(result['sources']) or 'N/A'}")
        print(f"Confidence: {result['confidence']}%  |  Time: {result['duration_ms']}ms")
        print("-" * 55)
