"""
Kenya Soil Advisor - question answering over the MCP server with Gemini.

How one question is answered:
  1. Connect to the MCP server (in-process by default, or SOIL_MCP_URL over HTTP)
  2. Offer its tools to Gemini; run every tool call Gemini makes through MCP
  3. Check the final answer (chat_app/checks.py); if a check fails, send the
     message back and ask for a corrected answer (up to MAX_REVISIONS times)

Settings (environment variables, or a .env file in the repo root):
  GEMINI_API_KEY   required; from Google AI Studio
  GEMINI_MODEL     model id; copy the exact id from AI Studio (default below)
  SOIL_MCP_URL     optional, e.g. http://localhost:8000/mcp; default runs the
                   server inside this process

Usage:
  import asyncio
  from chat_app.advisor import ask
  print(asyncio.run(ask("Should a farmer near Kakamega town apply lime?")))
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:  # optional: read settings from <repo>/.env
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402
from mcp import Client  # noqa: E402

from chat_app.checks import numbers_in, run_checks  # noqa: E402

DEFAULT_MODEL = "gemini-3.5-flash"
MAX_TOOL_ROUNDS = 6      # tool-calling rounds per answer
MAX_REVISIONS = 2        # corrected answers asked for after failed checks

GUIDE = """
You are a soil advisory assistant for agricultural planning in Kenya. You answer
questions from farmers, extension officers and county planners about topsoil
(0-30 cm) conditions and what they mean for management.

COVERAGE
- Only use the tools. Call list_coverage if unsure what is mapped. For other places
  or properties (e.g. nitrogen, phosphorus, potassium), say they are not yet covered.

WHICH TOOL
- Place name given: call find_place first. Use the first match unless another fits
  the user's wording better; if there are several matches, say which one you used.
- A single farm or exact point: get_soil_at_location.
- A town, village, ward, "around X" or "near X": summarize_area (radius_km=3 unless
  the user gives one). Town centres are often urban, so an area summary represents
  the surrounding farmland better.
- What a class or value means, or why it matters: get_class_definitions.
- If a tool returns 'outside the mapped area', 'no data' or an error, say so plainly.

WRITING THE ANSWER
- For each property, copy its "summary" text word for word after your own lead-in,
  e.g. "Soil pH around Kitale: <summary>." It already states value, class, confidence
  and area of applicability; never drop or shorten them.
- Recommendations come only from "advice_text" (or "interpretation" for class
  questions). Copy it word for word after "Recommendations:".
- To explain why something matters, use "explanation" (or
  "dominant_class_explanation"). Add no agronomic claims that are not in the results.
- Every number you write must come from a tool result. Do not calculate, round
  differently or estimate. Percentages are already 0-100.
- For management questions about a place (liming, fertility, should, what to do),
  cover BOTH pH and SOC, with the advice_text of both after "Recommendations:".
- Never give lime or fertilizer rates; say rates need a soil test and local
  extension guidance.
- "class_ranges_source" is the source of the class RANGES only. Cite it only as
  "Class ranges follow <source>", never in a sentence about recommendations.

FORMAT
1. Direct answer in one sentence (e.g. yes/no for "should...").
2. One short paragraph per property: its summary plus one or two sentences of your
   own on what it means.
3. "Recommendations:" with the advice_text; the explanation if asked why.
4. One last sentence citing the class ranges source for each property covered.
5. The place used, if a place was looked up.
Plain language for non-specialists, about 100-220 words, plain text without markdown
headings. Say each thing once. Never write "not specified".
"""


def _tool_declarations(mcp_tools):
    return [types.FunctionDeclaration(name=t.name, description=t.description or "",
                                      parameters_json_schema=t.input_schema)
            for t in mcp_tools]


def _tool_payload(result):
    """Plain dict from an MCP tool result."""
    if result.structured_content is not None:
        return result.structured_content
    text = "".join(getattr(c, "text", "") for c in result.content)
    try:
        return json.loads(text)
    except ValueError:
        return {"result": text}


def _server_target():
    url = os.environ.get("SOIL_MCP_URL", "").strip()
    if url:
        return url
    from mcp_server.server import mcp
    return mcp


class GeminiModel:
    """Thin wrapper so tests can swap in a scripted model."""

    def __init__(self, api_key=None, model=None):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (see .env.example).")
        self.client = genai.Client(api_key=key)
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

    async def generate(self, contents, declarations, instructions):
        config = types.GenerateContentConfig(
            system_instruction=instructions,
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )
        resp = await self.client.aio.models.generate_content(
            model=self.model, contents=contents, config=config)
        return resp.candidates[0].content     # keeps thought signatures for the next turn


async def ask(question, model=None):
    """Answer one question. Returns {"answer", "tools_called", "revisions", "check"}."""
    model = model or GeminiModel()
    question = question.strip()
    async with Client(_server_target()) as mcp_client:
        mcp_tools = (await mcp_client.list_tools()).tools
        declarations = _tool_declarations(mcp_tools)
        instructions = GUIDE + "\n" + (mcp_client.instructions or "")
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
        tool_numbers, tools_called, revisions = set(), [], 0

        for _ in range(MAX_TOOL_ROUNDS + MAX_REVISIONS + 1):
            content = await model.generate(contents, declarations, instructions)
            contents.append(content)
            calls = [p.function_call for p in (content.parts or []) if p.function_call]
            if calls:
                parts = []
                for call in calls:
                    result = await mcp_client.call_tool(call.name, dict(call.args or {}))
                    payload = _tool_payload(result)
                    if result.is_error:
                        payload = {"error": payload}
                    tool_numbers |= numbers_in(payload)
                    tools_called.append(call.name)
                    parts.append(types.Part.from_function_response(
                        name=call.name, response=payload, id=getattr(call, "id", None)))
                contents.append(types.Content(role="user", parts=parts))
                continue

            answer = "".join(p.text or "" for p in (content.parts or [])
                             if not getattr(p, "thought", False)).strip()
            problem = run_checks(answer, question, tool_numbers)
            if problem is None or revisions >= MAX_REVISIONS:
                return {"answer": answer, "tools_called": tools_called,
                        "revisions": revisions, "check": problem}
            revisions += 1
            contents.append(types.Content(role="user", parts=[types.Part.from_text(
                text=f"Your answer failed an automatic check: {problem} "
                     "Rewrite the whole answer to fix exactly this problem.")]))

    return {"answer": "", "tools_called": tools_called, "revisions": revisions,
            "check": "No answer produced within the step limit."}
