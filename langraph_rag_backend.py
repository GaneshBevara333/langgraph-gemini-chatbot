from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import os
import re
import shutil
import socket
import sqlite3
import tempfile
import threading
from datetime import date
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from urllib.parse import urlparse

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, trim_messages
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import requests

load_dotenv()

# -------------------
# 1. LLM + embeddings
# -------------------

# Models are tried in this order. If one fails (quota, timeout, overload),
# the next one is used automatically. Override in .env with GEMINI_MODELS=a,b,c
MODEL_NAMES = [
    m.strip()
    for m in os.getenv(
        "GEMINI_MODELS",
        "gemini-3.5-flash,gemini-3.5-flash-lite,gemini-2.5-flash,gemini-2.5-flash-lite",
    ).split(",")
    if m.strip()
]

# Max number of past messages sent to the model on each turn (saves tokens/quota).
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "30"))


# web_search uses the built-in Google Search of Gemini (DuckDuckGo is the backup).
USE_GOOGLE_SEARCH = os.getenv("USE_GOOGLE_SEARCH", "1") != "0"

# Name new chats with a short AI-written title (one small extra Gemini request per chat).
AI_CHAT_TITLES = os.getenv("AI_CHAT_TITLES", "1") != "0"


# Gemini 3+ models "think" before answering. The default (high) can take a minute
# after a tool result, so we ask for low. Use "" to switch this off.
GEMINI_THINKING = os.getenv("GEMINI_THINKING", "low").strip().lower()
GEMINI_TIMEOUT = int(os.getenv("GEMINI_TIMEOUT", "45"))  # seconds, per model


def _new_llm(name: str) -> ChatGoogleGenerativeAI:
    # max_retries=0: a failing call must not silently burn extra quota;
    # we move on to the next model instead.
    extra = {}
    if GEMINI_THINKING in ("minimal", "low", "medium", "high") and re.match(
        r"gemini-([3-9]|\d{2})", name
    ):
        extra["thinking_level"] = GEMINI_THINKING
    return ChatGoogleGenerativeAI(
        model=name, timeout=GEMINI_TIMEOUT, max_retries=0, **extra
    )


def build_model_chain(prepare):
    """Build one runnable that falls back through MODEL_NAMES in order.

    `prepare` receives a model and returns what should be used
    (e.g. `lambda m: m.bind_tools(tools)`).
    """
    runnables = [prepare(_new_llm(name)) for name in MODEL_NAMES]
    if len(runnables) == 1:
        return runnables[0]
    return runnables[0].with_fallbacks(runnables[1:])

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# -------------------
# 2. PDF store (per chat thread, saved to disk, several PDFs per chat)
# -------------------
RAG_DIR = os.getenv("RAG_DIR", "rag_store")
_STORES: Dict[str, Any] = {}  # in-memory cache of loaded FAISS indexes
_RAG_LOCK = threading.Lock()


def _thread_dir(thread_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", str(thread_id))
    return os.path.join(RAG_DIR, safe)


def _meta_path(thread_id: str) -> str:
    return os.path.join(_thread_dir(thread_id), "docs.json")


def thread_documents(thread_id: str) -> List[dict]:
    """List the PDFs indexed for a chat (survives app restarts)."""
    try:
        with open(_meta_path(thread_id), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return []


def _file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def pdf_already_indexed(file_bytes: bytes, thread_id: str) -> bool:
    digest = _file_hash(file_bytes)
    return any(d.get("hash") == digest for d in thread_documents(thread_id))


def _load_store(thread_id: str):
    """Return the FAISS index for a chat, loading it from disk if needed."""
    key = str(thread_id)
    if key in _STORES:
        return _STORES[key]
    index_dir = os.path.join(_thread_dir(key), "index")
    if os.path.isdir(index_dir):
        # Safe: these index files were written by this app, not downloaded.
        store = FAISS.load_local(
            index_dir, embeddings, allow_dangerous_deserialization=True
        )
        _STORES[key] = store
        return store
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Add a PDF to the chat's index (several PDFs per chat are supported) and
    save the index to disk so it survives restarts.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    key = str(thread_id)
    digest = _file_hash(file_bytes)
    name = filename or f"document-{digest}.pdf"

    with _RAG_LOCK:
        existing = thread_documents(key)
        for doc in existing:
            if doc.get("hash") == digest:
                return {**doc, "already_indexed": True}

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name
        try:
            pages = PyPDFLoader(temp_path).load()
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

        if not any(p.page_content.strip() for p in pages):
            raise ValueError(
                "No readable text found in this PDF (it may be a scanned image)."
            )

        # Keep the file name and 1-based page number on every chunk for citations.
        for page in pages:
            page.metadata = {
                "source": name,
                "page": int(page.metadata.get("page", 0)) + 1,
                "doc_hash": digest,
            }

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = [c for c in splitter.split_documents(pages) if c.page_content.strip()]

        store = _load_store(key)
        if store is None:
            store = FAISS.from_documents(chunks, embeddings)
        else:
            store.add_documents(chunks)

        os.makedirs(_thread_dir(key), exist_ok=True)
        store.save_local(os.path.join(_thread_dir(key), "index"))
        _STORES[key] = store

        info = {"filename": name, "hash": digest, "pages": len(pages), "chunks": len(chunks)}
        with open(_meta_path(key), "w", encoding="utf-8") as fh:
            json.dump([*existing, info], fh)
        return {**info, "already_indexed": False}


def search_documents(query: str, thread_id: Optional[str], k: int = 5):
    """Find the best passages across all PDFs of a chat. None = no documents."""
    if not thread_id:
        return None
    store = _load_store(str(thread_id))
    if store is None:
        return None
    # MMR = relevant AND diverse results (avoids 5 near-identical chunks).
    return store.max_marginal_relevance_search(query, k=k, fetch_k=20, lambda_mult=0.7)


def extract_sources(tool_content: Any) -> List[dict]:
    """Turn a rag_tool / web_search result into [{source, page, url, snippet}] for the UI."""
    try:
        data = json.loads(tool_content) if isinstance(tool_content, str) else tool_content
        passages = data.get("passages") or []
        web_sources = data.get("sources") or []
    except (ValueError, AttributeError, TypeError):
        return []
    sources, seen = [], set()
    for p in passages:  # PDF passages
        key = (p.get("source"), p.get("page"))
        if key in seen:
            continue
        seen.add(key)
        text = " ".join(str(p.get("text", "")).split())
        sources.append(
            {
                "source": p.get("source"),
                "page": p.get("page"),
                "url": None,
                "snippet": text[:300] + ("…" if len(text) > 300 else ""),
            }
        )
    for w in web_sources:  # web pages found by web_search
        if not isinstance(w, dict) or not w.get("url") or w["url"] in seen:
            continue
        seen.add(w["url"])
        sources.append(
            {"source": w.get("title") or w["url"], "page": None, "url": w["url"], "snippet": ""}
        )
    return sources


# -------------------
# 3. Tools
# -------------------
_ddg = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price for a ticker symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage.
    """
    key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not key:
        return {"error": "ALPHAVANTAGE_API_KEY is not set, so stock prices are unavailable."}
    try:
        r = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": key},
            timeout=10,
        )
        return r.json()
    except Exception as exc:
        return {"error": f"Could not fetch the stock price: {exc}"}


# ---- web search (Google Search grounding, DuckDuckGo as backup) ----
def _field(obj: Any, name: str) -> Any:
    """Read a field from a dict or an object."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _grounding_sources(response: Any) -> List[dict]:
    """Pull [{title, url}] out of a Gemini response that used Google Search."""
    meta = (getattr(response, "response_metadata", None) or {}).get("grounding_metadata") or {}
    sources, seen = [], set()
    for chunk in _field(meta, "grounding_chunks") or []:
        web = _field(chunk, "web")
        url = _field(web, "uri") if web else None
        if url and url not in seen:
            seen.add(url)
            sources.append({"title": _field(web, "title") or url, "url": url})
    return sources[:6]


def _google_search(query: str) -> Optional[dict]:
    """Ask Gemini with Google Search switched on. None if every model failed."""
    prompt = (
        f"Today is {date.today():%B %d, %Y}. Search the web and answer concisely "
        f"and factually, with specific details such as names, numbers and dates:\n{query}"
    )
    for name in MODEL_NAMES:
        try:
            response = _new_llm(name).bind_tools([{"google_search": {}}]).invoke(prompt)
            text = (response.text or "").strip()
            if text:
                return {"answer": text, "sources": _grounding_sources(response), "provider": "google"}
        except Exception:
            continue  # quota or timeout on this model: try the next one
    return None


@tool
def web_search(query: str) -> dict:
    """
    Search the web for current information: news, recent events, prices, sports,
    facts that may have changed. Returns an answer with source links.
    """
    if USE_GOOGLE_SEARCH:
        result = _google_search(query)
        if result:
            return result
    try:
        return {"answer": _ddg.invoke(query), "sources": [], "provider": "duckduckgo"}
    except Exception as exc:
        return {"error": f"Web search is unavailable right now: {exc}"}


# ---- read a web page ----
_USER_AGENT = "Mozilla/5.0 (compatible; LangGraphChatbot/1.0)"


def _is_public_url(url: str) -> bool:
    """Only plain http(s) pages on the public internet (blocks localhost and LAN)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parsed.hostname, None)}
        for address in addresses:
            ip = ipaddress.ip_address(address)
            if (
                ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified
            ):
                return False
    except (OSError, ValueError):
        return False
    return True


def _html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript|svg|head).*?>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<!--.*?-->", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr)>", "\n", raw)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


@tool
def read_webpage(url: str) -> dict:
    """
    Open a web page and return its readable text. Use it when the user gives a
    link and wants it summarised or asks a question about it.
    """
    if not _is_public_url(url):
        return {"error": "I can only open public http(s) web pages."}
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": _USER_AGENT}, stream=True)
        r.raise_for_status()
        if not _is_public_url(r.url):  # a redirect must not lead somewhere private
            return {"error": "That link redirects to a page I can't open."}
        body = b""
        for part in r.iter_content(65536):
            body += part
            if len(body) > 1_000_000:  # never download more than about 1 MB
                break
        raw = body.decode(r.encoding or "utf-8", errors="replace")
    except Exception as exc:
        return {"error": f"Could not open the page: {exc}"}
    text = _html_to_text(raw)
    if not text:
        return {"error": "The page has no readable text (it may need JavaScript)."}
    limit = 6000
    return {"url": url, "text": text[:limit], "truncated": len(text) > limit}


# ---- weather ----
_WEATHER_CODES = {
    0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
    75: "heavy snow", 80: "rain showers", 81: "heavy rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "severe thunderstorm with hail",
}


@tool
def get_weather(city: str) -> dict:
    """
    Get the current weather and today's forecast for a city (metric units).
    """
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=10,
        ).json()
        places = geo.get("results") or []
        if not places:
            return {"error": f"I couldn't find a place called '{city}'."}
        place = places[0]
        data = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                           "wind_speed_10m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": 1,
            },
            timeout=10,
        ).json()
        now, today = data["current"], data["daily"]
        name = ", ".join(p for p in (place.get("name"), place.get("admin1"), place.get("country")) if p)
        return {
            "place": name,
            "condition": _WEATHER_CODES.get(now.get("weather_code"), "unknown"),
            "temperature_c": now["temperature_2m"],
            "feels_like_c": now["apparent_temperature"],
            "humidity_percent": now["relative_humidity_2m"],
            "wind_kmh": now["wind_speed_10m"],
            "today_high_c": today["temperature_2m_max"][0],
            "today_low_c": today["temperature_2m_min"][0],
            "chance_of_rain_percent": today["precipitation_probability_max"][0],
        }
    except Exception as exc:
        return {"error": f"Could not fetch the weather: {exc}"}


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """
    Search the PDF document(s) uploaded to this chat and return the most relevant
    passages, each with its file name and page number. Use this for any question
    about the uploaded documents.
    """
    # The chat id comes from the run config, so the model never has to pass it.
    thread_id = ((config or {}).get("configurable") or {}).get("thread_id")
    docs = search_documents(query, thread_id)
    if docs is None:
        return {
            "error": "No document indexed for this chat. Ask the user to upload a PDF.",
            "query": query,
        }
    return {
        "query": query,
        "passages": [
            {
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page"),
                "text": d.page_content,
            }
            for d in docs
        ],
    }


tools = [web_search, read_webpage, get_weather, get_stock_price, calculator, rag_tool]
llm_with_tools = build_model_chain(lambda m: m.bind_tools(tools))

# -------------------
# 4. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 5. Nodes
# -------------------
def chat_node(state: ChatState, config=None):
    """LLM node that may answer or request a tool call."""
    system_message = SystemMessage(
        content=(
            "You are a helpful assistant. For any question about the user's uploaded "
            "PDF(s), call `rag_tool` and answer ONLY from the passages it returns. "
            "Cite every fact like (filename.pdf, p. 3). If the passages do not contain "
            "the answer, say so instead of guessing. If rag_tool reports no document, "
            "ask the user to upload a PDF. Use `web_search` for anything recent or "
            "that may have changed, `read_webpage` when the user shares a link, "
            "`get_weather` for weather, `get_stock_price` for share prices and "
            "`calculator` for arithmetic. When you use web search, mention the source "
            f"names. Today's date is {date.today():%B %d, %Y}."
        )
    )

    history = state["messages"]
    if len(history) > MAX_HISTORY_MESSAGES:
        trimmed = trim_messages(
            history,
            max_tokens=MAX_HISTORY_MESSAGES,
            token_counter=len,  # count messages, not tokens
            strategy="last",
            start_on="human",  # never start in the middle of a tool call
            include_system=False,
        )
        history = trimmed or history[-MAX_HISTORY_MESSAGES:]

    messages = [system_message, *history]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# -------------------
# 6. Checkpointer
# -------------------
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# -------------------
# 7. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 8. Helpers
# -------------------
def retrieve_all_threads():
    """All saved chat ids, oldest first (the sidebar shows the newest on top)."""
    newest_first: List[str] = []
    for checkpoint in checkpointer.list(None):  # checkpoints come newest first
        tid = checkpoint.config["configurable"]["thread_id"]
        if tid not in newest_first:
            newest_first.append(tid)
    return newest_first[::-1]


def thread_has_document(thread_id: str) -> bool:
    return bool(thread_documents(thread_id))


_TITLE_CACHE: Dict[str, str] = {}

# Custom chat names live in a small table in the same database file.
_titles_conn = sqlite3.connect("chatbot.db", check_same_thread=False)
_titles_lock = threading.Lock()
with _titles_lock:
    _titles_conn.execute(
        "CREATE TABLE IF NOT EXISTS thread_titles "
        "(thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)"
    )
    _titles_conn.commit()


def _custom_title(key: str) -> Optional[str]:
    with _titles_lock:
        row = _titles_conn.execute(
            "SELECT title FROM thread_titles WHERE thread_id = ?", (key,)
        ).fetchone()
    return row[0] if row else None


def thread_title(thread_id: str, max_len: int = 40) -> str:
    """Label for a chat: the name you gave it, else the start of its first message."""
    key = str(thread_id)
    if key in _TITLE_CACHE:
        return _TITLE_CACHE[key]
    custom = _custom_title(key)
    if custom:
        _TITLE_CACHE[key] = custom
        return custom
    try:
        state = chatbot.get_state(config={"configurable": {"thread_id": key}})
        for msg in state.values.get("messages", []):
            if isinstance(msg, HumanMessage):
                text = " ".join(msg.text.split())
                if text:
                    title = text if len(text) <= max_len else text[: max_len - 1].rstrip() + "…"
                    _TITLE_CACHE[key] = title
                    return title
    except Exception:
        pass
    return "New chat"


def rename_thread(thread_id: str, new_title: str) -> None:
    """Give a chat a custom name. An empty name goes back to the automatic one."""
    key = str(thread_id)
    title = " ".join((new_title or "").split())[:60]
    with _titles_lock:
        if title:
            _titles_conn.execute(
                "INSERT INTO thread_titles (thread_id, title) VALUES (?, ?) "
                "ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title",
                (key, title),
            )
        else:
            _titles_conn.execute("DELETE FROM thread_titles WHERE thread_id = ?", (key,))
        _titles_conn.commit()
    _TITLE_CACHE.pop(key, None)


def _clean_title(raw: str) -> str:
    """Make a model reply usable as a short sidebar title."""
    lines = (raw or "").strip().splitlines()
    title = lines[0] if lines else ""
    title = re.sub(r"^(title|chat title)\s*[:\-]\s*", "", title.strip(), flags=re.I)
    title = title.strip(" \t\"'`*#.!:;,")
    return " ".join(title.split()[:8])[:60]


def generate_chat_title(thread_id: str, user_message: str, assistant_reply: str) -> Optional[str]:
    """Write a short title for a new chat (like ChatGPT) and save it.

    Returns the title, or None if disabled, already named, or every model failed
    (the chat then keeps its automatic name from the first message).
    """
    key = str(thread_id)
    if not AI_CHAT_TITLES or _custom_title(key):
        return None
    prompt = (
        "Write a short title (2 to 5 words) for this conversation. Reply with ONLY "
        "the title: no quotes, no trailing punctuation, in the same language as the user.\n\n"
        f"User: {(user_message or '')[:500]}\n\nAssistant: {(assistant_reply or '')[:500]}"
    )
    # Cheaper "lite" models first, so titles use as little of the main quota as possible.
    for name in sorted(MODEL_NAMES, key=lambda n: "lite" not in n):
        try:
            title = _clean_title(_new_llm(name).invoke(prompt).text)
        except Exception:
            continue
        if title:
            rename_thread(key, title)
            return title
    return None


def delete_thread(thread_id: str) -> None:
    """Permanently remove a chat: its messages, custom name and uploaded PDFs."""
    key = str(thread_id)
    checkpointer.delete_thread(key)
    with _titles_lock:
        _titles_conn.execute("DELETE FROM thread_titles WHERE thread_id = ?", (key,))
        _titles_conn.commit()
    with _RAG_LOCK:
        _STORES.pop(key, None)
        shutil.rmtree(_thread_dir(key), ignore_errors=True)
    _TITLE_CACHE.pop(key, None)


def friendly_error(exc: BaseException) -> str:
    """Turn a raw API exception into a short message a user can act on."""
    text = f"{type(exc).__name__}: {exc}".upper()
    if "RESOURCE_EXHAUSTED" in text or "429" in text or "QUOTA" in text:
        return (
            "Gemini quota or rate limit reached for all configured models. "
            "Wait a bit and try again, or enable billing in Google AI Studio."
        )
    if "DEADLINE" in text or "504" in text or "TIMEOUT" in text or "TIMED OUT" in text:
        return "Gemini took too long to respond. Please try again in a moment."
    if "503" in text or "UNAVAILABLE" in text or "OVERLOADED" in text:
        return "Gemini is overloaded right now. Please try again in a moment."
    if (
        "API KEY" in text
        or "API_KEY" in text
        or "PERMISSION_DENIED" in text
        or "UNAUTHENTICATED" in text
        or "401" in text
        or "403" in text
    ):
        return "Your Gemini API key was rejected. Check GOOGLE_API_KEY in your .env file."
    if "CONNECTION" in text or "NAME RESOLUTION" in text or "NETWORK" in text:
        return "Could not reach Google's servers. Check your internet connection."
    return "Something went wrong while generating the reply."
