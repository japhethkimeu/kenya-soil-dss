"""
Deploy (or update) the Kenya Soil Advisor as a PUBLIC Hugging Face Space.

Uploads the Gemini + MCP chat app, the soil rasters and the thresholds table, and
stores the Gemini API key as a Space secret (never in the Space files).

Run from the repo root, after steps 3 and 4 have produced the rasters:
    python space/deploy_space.py --space <owner>/kenya-soil-advisor

Needs:
  a Hugging Face login with write access: run `hf auth login` once, or set
  HF_WRITE_TOKEN (Colab secret or environment variable)
  GEMINI_API_KEY (and optionally GEMINI_MODEL, DAILY_LIMIT) in .env or the environment

Docker Spaces need a paid Hugging Face plan (PRO) on the owner's account.
Re-running uploads the current files as a new commit, so it also updates the app.
"""
import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

REPO = Path(__file__).resolve().parent.parent      # repo root
SPACE_DIR = REPO / "space"

# (local path, path inside the Space)
FILES = [
    (SPACE_DIR / "Dockerfile", "Dockerfile"),
    (SPACE_DIR / "app.py", "app.py"),
    (SPACE_DIR / "requirements.txt", "requirements.txt"),
    (SPACE_DIR / "README.md", "README.md"),
    (REPO / "soil_dss" / "__init__.py", "soil_dss/__init__.py"),
    (REPO / "soil_dss" / "core.py", "soil_dss/core.py"),
    (REPO / "mcp_server" / "__init__.py", "mcp_server/__init__.py"),
    (REPO / "mcp_server" / "server.py", "mcp_server/server.py"),
    (REPO / "chat_app" / "__init__.py", "chat_app/__init__.py"),
    (REPO / "chat_app" / "advisor.py", "chat_app/advisor.py"),
    (REPO / "chat_app" / "checks.py", "chat_app/checks.py"),
    (REPO / "chat_app" / "app.py", "chat_app/app.py"),
    (REPO / "config" / "indicator_thresholds.csv", "config/indicator_thresholds.csv"),
]
# Files from the previous (smolagents) version of the Space, removed on deploy
OLD_FILES = ["agent/__init__.py", "agent/soil_tools.py", "agent/soil_agent.py"]
RASTER_GLOBS = [("outputs/maps", "*_0_30cm.tif"), ("outputs/indicators", "*_classes.tif")]


def get_secret(name):
    try:                                   # Colab secrets, when running in Colab
        from google.colab import userdata
        value = userdata.get(name)
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="<owner>/<space-name>")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
    except ImportError:
        pass
    write_token = get_secret("HF_WRITE_TOKEN")     # None -> use the `hf auth login` token
    gemini_key = get_secret("GEMINI_API_KEY")
    if not gemini_key:
        sys.exit("Set GEMINI_API_KEY in .env (see .env.example).")

    files = list(FILES)
    for folder, pattern in RASTER_GLOBS:
        found = sorted((REPO / folder).glob(pattern))
        if not found:
            sys.exit(f"No {pattern} in {folder}: run steps 3 and 4 first.")
        files += [(p, f"{folder}/{p.name}") for p in found]
    missing = [str(p) for p, _ in files if not p.exists()]
    if missing:
        sys.exit("Missing files:\n  " + "\n  ".join(missing))

    api = HfApi(token=write_token)
    api.create_repo(args.space, repo_type="space", space_sdk="docker",
                    private=False, exist_ok=True)
    api.update_repo_settings(args.space, repo_type="space", private=False)
    print(f"Space ready (public): {args.space}")

    print("Uploading:")
    for p, dest in files:
        print(f"  {dest:45s} {p.stat().st_size / 1e6:7.1f} MB")
    existing = set(api.list_repo_files(args.space, repo_type="space"))
    ops = [CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(p)) for p, dest in files]
    ops += [CommitOperationDelete(path_in_repo=f) for f in OLD_FILES if f in existing]
    api.create_commit(repo_id=args.space, repo_type="space", operations=ops,
                      commit_message="Deploy Kenya Soil Advisor (Gemini + MCP)")

    # Settings: the key is a secret (hidden); model and limit are plain variables
    api.add_space_secret(args.space, "GEMINI_API_KEY", gemini_key)
    for name in ("GEMINI_MODEL", "DAILY_LIMIT"):
        if os.environ.get(name):
            api.add_space_variable(args.space, name, os.environ[name])
    for old in ("HF_TOKEN",):                      # from the previous version
        try:
            api.delete_space_secret(args.space, old)
        except Exception:
            pass
    print("Stored GEMINI_API_KEY as a Space secret.")
    print(f"\nDone. Open https://huggingface.co/spaces/{args.space} "
          "(the first build takes a few minutes).")


if __name__ == "__main__":
    main()
