import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

st.set_page_config(page_title="Multi Utility Chatbot", page_icon="🤖", layout="wide")

# Settings come from .env locally, or from Streamlit secrets when deployed.
load_dotenv()
for _name in (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "ALPHAVANTAGE_API_KEY",
    "GEMINI_MODELS",
    "USE_GOOGLE_SEARCH",
    "MAX_HISTORY_MESSAGES",
):
    try:
        if _name in st.secrets and not os.getenv(_name):
            os.environ[_name] = str(st.secrets[_name])
    except Exception:
        pass  # no secrets file: that's fine

if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
    st.error("No Gemini API key found.")
    st.markdown(
        "Create a key at https://aistudio.google.com/apikey, then either put "
        "`GOOGLE_API_KEY=your_key` in a `.env` file next to this app, or add it to "
        "your Streamlit secrets when deployed. Restart the app afterwards."
    )
    st.stop()

from langraph_rag_backend import (
    chatbot,
    delete_thread,
    extract_sources,
    friendly_error,
    generate_chat_title,
    ingest_pdf,
    pdf_already_indexed,
    rename_thread,
    retrieve_all_threads,
    thread_documents,
    thread_title,
)


# =========================== Utilities ===========================
def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def merge_sources(existing, new):
    """Add new sources, skipping ones already listed (same file + page)."""
    seen = {(s["source"], s["page"], s.get("url")) for s in existing}
    for s in new:
        key = (s["source"], s["page"], s.get("url"))
        if key not in seen:
            existing.append(s)
            seen.add(key)
    return existing


# What the user sees while each tool runs: (while running, when finished)
TOOL_LABELS = {
    "web_search": ("🔎 Searching the web…", "Searched the web"),
    "duckduckgo_search": ("🔎 Searching the web…", "Searched the web"),
    "read_webpage": ("🌐 Reading the web page…", "Read a web page"),
    "get_weather": ("⛅ Checking the weather…", "Checked the weather"),
    "rag_tool": ("📄 Reading your PDF…", "Read your PDF"),
    "calculator": ("🧮 Calculating…", "Calculated"),
    "get_stock_price": ("📈 Fetching stock price…", "Fetched stock price"),
}


def tool_labels(name):
    return TOOL_LABELS.get(name, (f"🔧 Using `{name}`…", f"Used `{name}`"))


def rename_chat(thread_id):
    rename_thread(thread_id, st.session_state.get(f"rename-{thread_id}", ""))


def delete_chat(thread_id):
    delete_thread(thread_id)
    st.session_state["chat_threads"] = [
        t for t in st.session_state["chat_threads"] if str(t) != str(thread_id)
    ]
    reset_chat()


def load_conversation(thread_id):
    """Rebuild the visible chat (with source citations) from saved state."""
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    history, pending_sources = [], []
    for msg in state.values.get("messages", []):
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": msg.text})
            pending_sources = []
        elif isinstance(msg, ToolMessage):
            if msg.name in ("rag_tool", "web_search"):
                merge_sources(pending_sources, extract_sources(msg.content))
        elif isinstance(msg, AIMessage) and msg.text.strip():
            if history and history[-1]["role"] == "assistant":
                history[-1]["content"] += "\n\n" + msg.text
            else:
                history.append({"role": "assistant", "content": msg.text})
            if pending_sources:
                history[-1]["sources"] = list(pending_sources)
    return history


def open_chat(thread_id):
    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = load_conversation(thread_id)


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📄 Sources ({len(sources)})"):
        for s in sources:
            if s.get("url"):
                st.markdown(f"🔗 [{s['source']}]({s['url']})")
            else:
                st.markdown(f"**{s['source']}** · page {s['page']}")
                st.caption(s["snippet"])


# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
threads = st.session_state["chat_threads"][::-1]

# ============================ Sidebar ============================
st.sidebar.title("LangGraph PDF Chatbot")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

if st.session_state["message_history"]:
    with st.sidebar.expander("⚙️ Chat options"):
        st.text_input(
            "Chat name",
            value=thread_title(thread_key),
            max_chars=60,
            key=f"rename-{thread_key}",
        )
        st.button(
            "Save name",
            key=f"save-{thread_key}",
            on_click=rename_chat,
            args=(thread_key,),
            use_container_width=True,
        )
        st.divider()
        confirm_delete = st.checkbox(
            "Yes, permanently delete this chat and its PDFs",
            key=f"confirm-del-{thread_key}",
        )
        st.button(
            "🗑️ Delete chat",
            key=f"del-{thread_key}",
            disabled=not confirm_delete,
            on_click=delete_chat,
            args=(thread_key,),
            use_container_width=True,
        )

# --- Documents for this chat (PDFs are saved to disk, so they survive restarts)
st.sidebar.subheader("Documents in this chat")
docs_box = st.sidebar.container()

uploaded_pdfs = st.sidebar.file_uploader(
    "Add PDF(s) to this chat",
    type=["pdf"],
    accept_multiple_files=True,
    key=f"uploader-{thread_key}",  # one uploader per chat, so files never leak across chats
)
for pdf in uploaded_pdfs or []:
    data = pdf.getvalue()
    if pdf_already_indexed(data, thread_key):
        continue
    with st.sidebar.status(f"Indexing {pdf.name}…", expanded=True) as status_box:
        try:
            ingest_pdf(data, thread_id=thread_key, filename=pdf.name)
            status_box.update(label=f"✅ {pdf.name} indexed", state="complete", expanded=False)
        except ValueError as exc:  # e.g. scanned PDF with no text
            status_box.update(label=f"❌ {pdf.name}", state="error", expanded=True)
            st.error(str(exc))
        except Exception as exc:
            status_box.update(label=f"❌ {pdf.name}", state="error", expanded=True)
            st.error(friendly_error(exc))

with docs_box:
    docs = thread_documents(thread_key)
    if docs:
        for d in docs:
            st.caption(f"📄 {d['filename']} · {d['pages']} pages · {d['chunks']} chunks")
    else:
        st.caption("No PDF indexed yet.")

# --- Past conversations, named after the first message
st.sidebar.subheader("Past conversations")
if not threads:
    st.sidebar.write("No past conversations yet.")
else:
    for thread_id in threads:
        is_current = str(thread_id) == thread_key
        label = thread_title(thread_id)
        if label == "New chat" and not is_current:
            continue  # hide empty chats that were never used
        st.sidebar.button(
            label,
            key=f"side-thread-{thread_id}",
            use_container_width=True,
            type="primary" if is_current else "secondary",
            on_click=open_chat,
            args=(thread_id,),
        )

# ============================ Main Layout ========================
st.title("Multi Utility Chatbot")

# Chat area
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources"))

user_input = st.chat_input("Ask about your document or use tools")

if user_input:
    is_first_turn = not st.session_state["message_history"]
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None, "used": []}
        turn_sources = []

        def show_status(label):
            if status_holder["box"] is None:
                status_holder["box"] = st.status(label, expanded=True)
            else:
                status_holder["box"].update(label=label, state="running", expanded=True)

        def ai_only_stream():
            just_ran_tool = False
            wrote_text = False
            for message_chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", None) or "tool"
                    if tool_name in ("rag_tool", "web_search"):
                        merge_sources(turn_sources, extract_sources(message_chunk.content))
                    done_label = tool_labels(tool_name)[1]
                    if done_label not in status_holder["used"]:
                        status_holder["used"].append(done_label)
                    show_status("✅ " + ", ".join(status_holder["used"]) + " — writing the answer…")
                    just_ran_tool = True

                if isinstance(message_chunk, AIMessage):
                    # The model announces a tool call before it runs: show it right away.
                    for call in getattr(message_chunk, "tool_call_chunks", None) or []:
                        if call.get("name"):
                            show_status(tool_labels(call["name"])[0])
                    text = message_chunk.text
                    if text:
                        if just_ran_tool and wrote_text:
                            yield "\n\n"
                        just_ran_tool = False
                        wrote_text = True
                        yield text

        ai_message = None
        try:
            ai_message = st.write_stream(ai_only_stream())
        except Exception as exc:
            if status_holder["box"] is not None:
                status_holder["box"].update(
                    label="⚠️ Tool step interrupted", state="error", expanded=False
                )
            st.error(friendly_error(exc))
            with st.expander("Technical details"):
                st.code(f"{type(exc).__name__}: {str(exc)[:1500]}")
        else:
            if status_holder["box"] is not None:
                status_holder["box"].update(
                    label="✅ " + ", ".join(status_holder["used"] or ["Done"]),
                    state="complete",
                    expanded=False,
                )
            render_sources(turn_sources)

    if ai_message:
        entry = {"role": "assistant", "content": ai_message}
        if turn_sources:
            entry["sources"] = turn_sources
        st.session_state["message_history"].append(entry)
        # Name the new chat, then refresh once so the sidebar shows the title.
        if is_first_turn:
            try:
                generate_chat_title(thread_key, user_input, ai_message)
            except Exception:
                pass  # keep the automatic name (start of the first message)
            st.rerun()
