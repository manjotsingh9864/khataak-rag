#!/bin/bash
# ─────────────────────────────────────────────────────────
#  Khataak AI RAG System — Quick Start Script
#  Run: bash scripts/start.sh
# ─────────────────────────────────────────────────────────

echo ""
echo "  🧠  KHATAAK AI — RAG Knowledge Engine"
echo "  ──────────────────────────────────────"
echo "  Local AI · Free · Private · No API Cost"
echo ""

# Check Ollama
if ! command -v ollama &> /dev/null; then
  echo "❌ Ollama not installed. Run: curl -fsSL https://ollama.ai/install.sh | sh"
  exit 1
fi

# Pull models if not present
echo "📦 Checking models..."
ollama pull llama3.1:8b
ollama pull nomic-embed-text
echo ""

# Install Python deps
echo "📦 Installing Python dependencies..."
pip install -r requirements.txt --break-system-packages -q
echo ""

# Index documents
echo "📄 Indexing documents from ./docs/ ..."
python -m app.rag_engine
echo ""

# Start API in background
echo "🚀 Starting API server on port 8000..."
uvicorn app.api:app --host 0.0.0.0 --port 8000 &
API_PID=$!
sleep 3

# Start UI
echo "🎨 Starting Chat UI on port 8501..."
echo ""
echo "  ✅ API:  http://localhost:8000/docs"
echo "  ✅ Chat: http://localhost:8501"
echo "  ✅ Login: admin / secret"
echo ""
streamlit run app/ui.py

# Cleanup on exit
kill $API_PID 2>/dev/null
