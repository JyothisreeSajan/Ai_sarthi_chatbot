"""Streamlit frontend for testing the Search Service.

Run the backend first:   python main.py   (or: uvicorn main:app --reload)
Then run this:           streamlit run frontend/app.py
"""
import os
import uuid
from datetime import datetime
from urllib.parse import quote

import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("CHAT_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Search Service", page_icon="🔎", layout="centered")

# ---------- Session state ----------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []  # {role, content, rewritten_query?, sources?}
st.session_state.setdefault("show_previous", False)
st.session_state.setdefault("previous_sessions", [])
st.session_state.setdefault("prev_error", None)


def auth_headers() -> dict:
    return {"x-authenticated-user-token": st.session_state.get("auth_token", "").strip()}


# ---------- Callbacks ----------
# Callbacks (not inline code) because Streamlit doesn't allow assigning st.session_state.session_id
# after the widget with that key has been drawn in the same run.
def new_chat():
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())


def fetch_previous_sessions():
    base = st.session_state.api_url.rstrip("/")
    r = requests.get(f"{base}/users/me/sessions", headers=auth_headers(), timeout=10)
    r.raise_for_status()
    return r.json()["sessions"]


def toggle_previous_sessions():
    st.session_state.show_previous = not st.session_state.show_previous
    st.session_state.prev_error = None
    if st.session_state.show_previous:  # fetched only on click
        try:
            st.session_state.previous_sessions = fetch_previous_sessions()
        except requests.RequestException as e:
            st.session_state.prev_error = f"Could not load sessions: {e}"
            st.session_state.previous_sessions = []


def open_session(session_id: str):
    base = st.session_state.api_url.rstrip("/")
    try:
        r = requests.get(f"{base}/sessions/{quote(session_id, safe='')}/messages",
                         headers=auth_headers(), timeout=10)
        r.raise_for_status()
        st.session_state.messages = r.json()["messages"]  # {role, content}; no sources for old turns
        st.session_state.session_id = session_id
        st.session_state.prev_error = None
    except requests.RequestException as e:
        st.session_state.prev_error = f"Could not open session: {e}"


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", DEFAULT_API_URL, key="api_url")
    st.text_input("Auth token", type="password", key="auth_token",
                  help="iGOT token sent as x-authenticated-user-token (or a test user id when AUTH_DISABLED=true)")
    st.text_input("Session ID", key="session_id")
    show_debug = st.checkbox("Show rewritten query & sources", value=True)
    st.button("New chat", use_container_width=True, on_click=new_chat)

    st.button("🕘 Previous sessions", use_container_width=True,
              on_click=toggle_previous_sessions)
    if st.session_state.show_previous:
        if st.session_state.prev_error:
            st.error(st.session_state.prev_error)
        elif not st.session_state.previous_sessions:
            st.caption("No previous sessions yet.")
        for s in st.session_state.previous_sessions:
            when = datetime.fromtimestamp(s["last_active"]).strftime("%d %b %H:%M")
            st.button(f"{s['title'] or 'Untitled'} · {when}", key=f"prev_{s['session_id']}",
                      use_container_width=True, on_click=open_session, args=(s["session_id"],))


def render_debug(msg: dict):
    if msg.get("rewritten_query"):
        st.caption(f"🔎 Rewritten query: {msg['rewritten_query']}")
    sources = msg.get("sources") or []
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for i, s in enumerate(sources, 1):
                st.markdown(f"**[{i}]** id `{s['id']}` · rerank score `{s['score']:.3f}`")
                st.json(s["payload"], expanded=False)


# ---------- Chat history ----------
st.title("🔎 Search Service")
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant" and show_debug:
            render_debug(m)

# ---------- New message ----------
if query := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and generating answer..."):
                resp = requests.post(
                    f"{api_url.rstrip('/')}/chat",
                    headers=auth_headers(),
                    json={"session_id": st.session_state.session_id,
                          "conversation_id": str(uuid.uuid4()), "query": query},
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()
            msg = {
                "role": "assistant",
                "content": data["answer"],
                "rewritten_query": data.get("rewritten_query"),
                "sources": data.get("sources", []),
            }
            st.markdown(msg["content"])
            if show_debug:
                render_debug(msg)
            st.session_state.messages.append(msg)
        except requests.RequestException as e:
            st.error(f"Request failed: {e}")
