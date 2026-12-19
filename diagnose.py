"""Quick check: how fast is each Gemini model, and does Google Search work?

Run:  python diagnose.py
Shows the time taken or the exact error for each step, so you can see which
model is slow or failing (quota, timeout, bad key).
"""
import time

from dotenv import load_dotenv

load_dotenv()

import langraph_rag_backend as b  # noqa: E402


def timed(label, fn):
    start = time.time()
    try:
        out = fn()
        if out is None:
            print(f"FAIL {label}: {time.time() - start:.1f}s | every model failed or returned nothing")
        else:
            print(f"OK   {label}: {time.time() - start:.1f}s | {str(out)[:90]!r}")
    except Exception as exc:
        print(f"FAIL {label}: {time.time() - start:.1f}s | {type(exc).__name__}: {str(exc)[:200]}")


print(f"Models: {b.MODEL_NAMES} | thinking={b.GEMINI_THINKING or 'default'} | timeout={b.GEMINI_TIMEOUT}s\n")
for name in b.MODEL_NAMES:
    timed(f"{name} (plain question)", lambda n=name: b._new_llm(n).invoke("Reply with the single word: hello").text)
timed("Google Search (web_search tool)", lambda: b._google_search("What is the capital of France?"))
