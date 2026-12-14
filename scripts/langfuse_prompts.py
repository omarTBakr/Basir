"""Version every LLM prompt in Langfuse: push the code's texts, or list what Langfuse serves.

    uv run python scripts/langfuse_prompts.py            # push changed prompts as new production versions
    uv run python scripts/langfuse_prompts.py --list     # versions and labels in Langfuse, and which one serves
    uv run python scripts/langfuse_prompts.py --dry-run  # say what would be pushed

Every prompt is in the registry `basir/prompts.py` (`PROMPTS`): the Ask system prompt, the people, teach and
owner parts, the pending-question hints and the picture check, one Langfuse prompt per language (`<name>-<lang>`).
The code stays the reviewed source: a prompt whose text equals Langfuse's
production version is left alone, a changed one becomes a new version labelled `production` with the
git commit in its message. A version edited in the Langfuse UI and promoted to production serves
straight away (the Console re-reads it within a minute); copy it back into basir/prompts.py to keep it.
Needs the Langfuse keys in env/.env (scripts/stack.sh up --langfuse sets them).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from basir.prompts import PROMPTS, langfuse_name
from utilities.config import get_settings
from utilities.tracing import PROMPT_LABEL, flush, get_tracer


def _commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "diff", "--quiet", "--", "basir/prompts.py"], check=False).returncode
        return out.stdout.strip() + ("+changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _all() -> list[tuple[str, str, str, str]]:
    """(registry name, language, Langfuse name, the code's text) of every prompt."""
    return [
        (base, lang, langfuse_name(base, lang), text) for base, texts in PROMPTS.items() for lang, text in texts.items()
    ]


def _production(tracer: Any, name: str) -> Any | None:
    try:
        return tracer.get_prompt(name, label=PROMPT_LABEL, type="text", cache_ttl_seconds=0, max_retries=0)
    except Exception:
        return None


def push(tracer: Any, dry_run: bool) -> int:
    commit = _commit()
    for base, lang, name, text in _all():
        current = _production(tracer, name)
        if current is not None and getattr(current, "prompt", None) == text:
            print(f"{name}: unchanged (v{current.version} serves)")
            continue
        if dry_run:
            print(f"{name}: would push a new version" + (f" over v{current.version}" if current else " (first)"))
            continue
        created = tracer.create_prompt(
            name=name,
            prompt=text,
            labels=[PROMPT_LABEL],
            tags=[base.split("-")[0], base, lang],
            type="text",
            commit_message=f"basir/prompts.py at {commit}",
        )
        print(f"{name}: pushed v{created.version} ({PROMPT_LABEL})")
    return 0


def list_versions(tracer: Any) -> int:
    api = tracer.api
    for _, _, name, text in _all():
        try:
            meta = api.prompts.list(name=name)
        except Exception as e:
            print(f"{name}: not in Langfuse ({type(e).__name__})")
            continue
        for item in getattr(meta, "data", []):
            print(f"{item.name}: versions {item.versions}, labels {item.labels}, updated {item.last_updated_at}")
        current = _production(tracer, name)
        same = current is not None and current.prompt == text
        version = current.version if current else "-"
        print(f"  production: v{version}" + (" = the code" if same else " (differs from the code)"))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="List versions and labels instead of pushing.")
    parser.add_argument("--dry-run", action="store_true", help="Say what would be pushed, push nothing.")
    args = parser.parse_args()
    if not get_settings().langfuse_enabled:
        print("Langfuse keys are not set in env/.env (scripts/stack.sh up --langfuse sets them)", file=sys.stderr)
        return 1
    tracer = get_tracer()
    if tracer is None:
        print("Langfuse client did not start (see the warning above)", file=sys.stderr)
        return 1
    try:
        return list_versions(tracer) if args.list else push(tracer, args.dry_run)
    finally:
        flush()


if __name__ == "__main__":
    sys.exit(main())
