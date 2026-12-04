"""
Kenya Soil Advisor - Hugging Face Space entry point.

Runs the Gemini + MCP chat app (chat_app/app.py). The Space needs:
  chat_app/, mcp_server/, soil_dss/, config/indicator_thresholds.csv,
  outputs/maps/<prop>_0_30cm.tif, outputs/indicators/<prop>_classes.tif
and the Space secret GEMINI_API_KEY (set by space/deploy_space.py).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("SOIL_DSS_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT))

from chat_app.app import demo  # noqa: E402

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(
        server_name=os.environ.get("HOST", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", "7860")))
