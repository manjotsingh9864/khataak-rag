"""
Khataak AI — Streamlit Chat UI
================================
Beautiful chat interface for the RAG system.
Run: streamlit run app/ui.py
"""

import streamlit as st
import requests
import json
from datetime import datetime

# ─── CONFIG ──────────────────────────────────────────────────────────
API_URL   = "http://localhost:8000"
APP_TITLE = "Khataak AI — Knowledge Engine"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CUSTOM CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
  .main { background: #0D1117; }
  .stApp { background: #0D1117; }
  .chat-msg-user {
    background: #1E293B; border-radius: 12px; padding: 12px 16px;
    margin: 8px 0; color: #F8FAFC; border-left: 3px solid #7C3AED;
  }
  .chat-msg-ai {
    background: #0F1B2D; border-radius: 12px; padding: 12px 16px;
    margin: 8px 0; color: #F8FAFC; border-left: 3px solid #0D9488;
  }
  .source-badge {
    background: #1E293B; border: 1px solid #334155; border-radius: 6px;
    padding: 2px 10px; font-size: 11px; color: #94A3B8; margin: 2px;
    display: inline-block;
  }
  .conf-bar { height: 6px; border-radius: 3px; margin-top: 4px; }
  .metric-box {
    background: #1E293B; border-radius: 10px; padding: 10px 14px;
    text-align: center; border: 1px solid #334155;
  }
</style>
""", unsafe_allow_html=True)


# ─── SESSION STATE ───────────────────────────────────────────────────
if "token"    not in st.session_state: st.session_state.token    = None
if "role"     not in st.session_state: st.session_state.role     = None
if "username" not in st.session_state: st.session_state.username = None
if "messages" not in st.session_state: st.session_state.messages = []


# ─── SIDEBAR ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Khataak AI")
    st.markdown("*Local AI · No API Cost · Private*")
    st.divider()

    if not st.session_state.token:
        st.markdown("### Login")
        username = st.text_input("Username", value="admin")
        password = st.text_input("Password", type="password", value="secret")

        if st.button("Login", use_container_width=True, type="primary"):
            try:
                resp = requests.post(f"{API_URL}/auth/login",
                    data={"username": username, "password": password})
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.token    = data["access_token"]
                    st.session_state.role     = data["role"]
                    st.session_state.username = username
                    st.success(f"Welcome, {data['full_name']}!")
                    st.rerun()
                else:
                    st.error("Wrong username or password")
            except Exception:
                st.error("Cannot connect to API. Is it running?")
    else:
        st.success(f"✓ Logged in as **{st.session_state.username}**")
        st.info(f"Role: **{st.session_state.role.upper()}**")

        if st.button("Logout", use_container_width=True):
            for k in ["token", "role", "username", "messages"]:
                st.session_state[k] = None if k != "messages" else []
            st.rerun()

        st.divider()

        # Admin tools
        if st.session_state.role == "admin":
            st.markdown("### Admin Tools")

            uploaded = st.file_uploader("Upload Document", type=["pdf", "txt", "docx"])
            if uploaded and st.button("Index Document"):
                with st.spinner("Indexing..."):
                    resp = requests.post(
                        f"{API_URL}/admin/upload",
                        files={"file": (uploaded.name, uploaded.getvalue())},
                        headers={"Authorization": f"Bearer {st.session_state.token}"},
                    )
                if resp.status_code == 200:
                    st.success(f"✓ {resp.json()['message']}")
                else:
                    st.error("Upload failed")

            if st.button("View Query Logs"):
                resp = requests.get(f"{API_URL}/admin/logs",
                    headers={"Authorization": f"Bearer {st.session_state.token}"})
                if resp.status_code == 200:
                    logs = resp.json()["logs"]
                    for log in logs[:5]:
                        st.caption(f"**{log['user']}** • {log['timestamp'][:16]}")
                        st.caption(f"Q: {log['question'][:60]}...")
                        st.caption(f"Conf: {log['confidence']}%")
                        st.divider()

        st.divider()
        st.caption("Powered by Ollama · Llama 3.1 · ChromaDB")
        st.caption("100% Local · No API fees")


# ─── MAIN CHAT UI ────────────────────────────────────────────────────
st.markdown(f"# 🧠 {APP_TITLE}")

if not st.session_state.token:
    st.info("Please login from the sidebar to start asking questions.")
    st.markdown("""
    **Demo credentials:**
    - `admin` / `secret` — Full access to all documents
    - `hr_manager` / `secret` — HR documents only
    - `employee` / `secret` — Public documents only
    """)
    st.stop()

# Quick question buttons
st.markdown("**Quick questions:**")
cols = st.columns(4)
quick = [
    "What is our leave policy?",
    "How to raise an IT ticket?",
    "What are the expense rules?",
    "What is our data privacy policy?",
]
for i, q in enumerate(quick):
    if cols[i].button(q, use_container_width=True):
        st.session_state.messages.append({"role": "user", "content": q})
        st.rerun()

st.divider()

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-msg-user">👤 <b>You:</b> {msg["content"]}</div>',
                    unsafe_allow_html=True)
    else:
        data = msg["content"]
        st.markdown(f'<div class="chat-msg-ai">🧠 <b>Khataak AI:</b><br>{data["answer"]}</div>',
                    unsafe_allow_html=True)

        # Sources
        if data.get("sources"):
            st.markdown("**Sources:** " + "".join(
                f'<span class="source-badge">📄 {s}</span>' for s in data["sources"]
            ), unsafe_allow_html=True)

        # Metrics row
        c1, c2, c3 = st.columns(3)
        c1.metric("Confidence", f"{data['confidence']}%")
        c2.metric("Response Time", f"{data['duration_ms']}ms")
        c3.metric("Chunks Used", data['chunks_used'])

        st.divider()

# Chat input
if prompt := st.chat_input("Ask anything about company documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.spinner("🔍 Searching documents..."):
        try:
            resp = requests.post(
                f"{API_URL}/query",
                json={"question": prompt},
                headers={"Authorization": f"Bearer {st.session_state.token}"},
                timeout=120,
            )
            if resp.status_code == 200:
                result = resp.json()
                st.session_state.messages.append({"role": "assistant", "content": result})
            else:
                st.error(f"API error: {resp.status_code} — {resp.text}")
        except requests.exceptions.Timeout:
            st.error("Request timed out. The LLM is still loading — try again in a moment.")
        except Exception as e:
            st.error(f"Connection error: {e}. Make sure the API is running.")

    st.rerun()
