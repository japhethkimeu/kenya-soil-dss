"""
Kenya Soil Advisor - Gradio chat app (Gemini + MCP server).

Run locally (from the repo root, with GEMINI_API_KEY in .env):
    python chat_app/app.py
then open http://127.0.0.1:7860

Each question runs on its own, so visitors never share conversation state.
A daily question limit (DAILY_LIMIT, default 200) protects the Gemini credit.
"""
import datetime as dt
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr  # noqa: E402

from chat_app.advisor import GeminiModel, ask  # noqa: E402

DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "200"))

TITLE = "Kenya Soil Advisor (prototype)"
INTRO = """
Ask about **soil pH and soil organic carbon** in **Kakamega and Trans Nzoia**
counties: for a place ("around Kitale", "within 5 km of Malava") or what a class means.
Answers come only from the project's soil maps and indicator table, with confidence and
how well the area is represented by the sampled sites.
"""
NOTICE = """
**Prototype, for testing only.** Maps are modelled from legacy soil data. Not a
substitute for a soil test or local extension advice; no lime or fertilizer rates are
given. Built on an open MCP server: [kenya-soil-dss on GitHub](https://github.com/japhethkimeu/kenya-soil-dss).
Contact: Japheth Kimeu (FAO Kenya), Japheth.Kimeu@fao.org
"""
EXAMPLES = [
    "What is the soil pH around Kitale, and does it need liming?",
    "Should a farmer near Kakamega town apply lime? Also comment on organic carbon.",
    "Summarize soil conditions within 5 km of Malava.",
    "What pH values count as strongly acid, and why does it matter for maize?",
]

_lock = threading.Lock()
_count = {"day": None, "n": 0}
_model = None


def _within_limit():
    with _lock:
        today = dt.date.today()
        if _count["day"] != today:
            _count.update(day=today, n=0)
        if _count["n"] >= DAILY_LIMIT:
            return False
        _count["n"] += 1
        return True


async def answer(message, history):
    global _model
    message = (message or "").strip()
    if not message:
        return "Please type a question."
    if not _within_limit():
        return ("The advisor has reached today's question limit for this prototype. "
                "Please try again tomorrow.")
    try:
        _model = _model or GeminiModel()
        result = await ask(message, model=_model)
    except Exception as e:  # keep the app usable whatever goes wrong
        msg = str(e)
        if "GEMINI_API_KEY" in msg:
            return "The advisor is not configured yet (missing Gemini API key)."
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            return "The advisor is busy right now. Please try again in a minute."
        print(f"[advisor error] {e!r}", file=sys.stderr)
        return ("Sorry, the advisor could not answer this question. "
                "Please rephrase it or try again in a moment.")
    text = result["answer"]
    if not text:
        return "Sorry, no answer was produced. Please rephrase the question."
    return text


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}")
    gr.Markdown(INTRO)
    gr.ChatInterface(
        fn=answer,
        examples=EXAMPLES,
        cache_examples=False,
        chatbot=gr.Chatbot(height=480, placeholder="Answers take about 5-20 seconds."),
    )
    gr.Markdown(NOTICE)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(
        server_name=os.environ.get("HOST", "127.0.0.1"),
        server_port=int(os.environ.get("PORT", "7860")))
