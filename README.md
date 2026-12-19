# Multi Utility Chatbot (LangGraph + Gemini + Streamlit)

A chatbot built with **LangGraph** and **Google Gemini**. It remembers your chats, answers questions about your PDFs with page citations, and can search the web, read web pages, check the weather, fetch stock prices and do maths.

## Features

- **Chat with your PDFs**: upload one or more PDFs per chat; answers cite the file and page, and a *Sources* box shows the matching excerpts. PDFs are saved to disk, so they are still there after a restart.
- **Web search with sources**: uses Gemini's built-in Google Search (DuckDuckGo is the automatic backup) and lists the links it used.
- **More tools**: read a web page from a link, weather for any city, stock prices (Alpha Vantage), calculator.
- **Saved conversations**: chats are stored in SQLite and get a short AI-written title (like ChatGPT); rename or delete them from *Chat options*.
- **Streaming replies** with live status such as "🔎 Searching the web…".
- **Reliable on the free tier**: if a Gemini model hits its quota, times out or is overloaded, the next model in the list is used automatically; errors are shown as short, readable messages; long chats are trimmed before they are sent to the model.

## Quick start

You need **Python 3.10+** and a free Gemini API key from <https://aistudio.google.com/apikey>.

```bash
# 1. create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

# 2. install the latest packages
pip install -r requirements.txt

# 3. add your key: copy .env.example to .env and fill in GOOGLE_API_KEY
#    (Windows: copy .env.example .env)

# 4. run
streamlit run streamlit_rag_frontend.py
```

The app opens at <http://localhost:8501>. If Streamlit asks for an email the first time, just press Enter.

## Settings (`.env`)

| Variable | Needed? | What it does |
|---|---|---|
| `GOOGLE_API_KEY` | yes | Your Gemini API key |
| `ALPHAVANTAGE_API_KEY` | no | Enables the stock price tool |
| `GEMINI_MODELS` | no | Comma-separated models, tried in order |
| `USE_GOOGLE_SEARCH` | no | `1` (default) = Google Search, `0` = DuckDuckGo only |
| `MAX_HISTORY_MESSAGES` | no | Past messages sent each turn (default 30) |
| `AI_CHAT_TITLES` | no | `1` (default) = AI-written chat titles, `0` = use the first message |

## Project layout

| File | Purpose |
|---|---|
| `streamlit_rag_frontend.py` | **The main app** (UI) |
| `langraph_rag_backend.py` | LangGraph graph, tools, PDF index, chat storage |
| `streamlit_frontend*.py`, `langgraph_*backend.py` | Earlier step-by-step versions (basic chat, streaming, database, tools, MCP) kept for learning |
| `chatbot.db` | Saved chats (created automatically) |
| `rag_store/` | Saved PDF indexes (created automatically) |

## Deploy free on Streamlit Community Cloud

1. Push this project to a GitHub repository. `.env`, `chatbot.db` and `rag_store/` are already in `.gitignore`, so your key is not uploaded.
2. On <https://share.streamlit.io> choose **Create app**, pick the repository, and set the main file to `streamlit_rag_frontend.py`.
3. Under **Advanced settings**, pick Python 3.12 and paste your secrets:
   ```toml
   GOOGLE_API_KEY = "your_gemini_key_here"
   ```
4. Deploy.

Note: the free hosting has temporary storage, so saved chats and PDFs can be wiped when the app restarts or goes to sleep. Everything works, but treat deployed history as short-lived.

## Troubleshooting

- **"Quota or rate limit reached"**: the free tier allows only a small number of requests per day for each model. Wait, add more models to `GEMINI_MODELS`, or enable billing in Google AI Studio.
- **Nothing happens after sending a message**: check the terminal for errors, and make sure `.env` is in the same folder as the app and has `GOOGLE_API_KEY=...` with no quotes.
- **Scanned PDF is rejected**: the PDF has only images and no text; run OCR on it first.
