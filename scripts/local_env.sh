#!/usr/bin/env bash
# Build (or bring up to date) Basir's Python environment on the laptop's own disk (docs/49).
#
# On the USB drive, the first `import torch, transformers, …` after boot takes about 105 s, most of a cold start;
# from the laptop's disk it takes about 4 s. The environment is rebuilt from uv.lock, so it matches .venv exactly.
#
#   scripts/local_env.sh                       # into ~/.cache/basir/venv (BASIR_LOCAL_VENV picks another folder)
#   export UV_PROJECT_ENVIRONMENT=~/.cache/basir/venv   # then `uv run …` uses it (add it to ~/.zshrc to keep it)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${BASIR_LOCAL_VENV:-$HOME/.cache/basir/venv}"
cd "$ROOT"
# --link-mode=copy: the uv cache is on the USB drive too, and links cannot cross file systems
UV_PROJECT_ENVIRONMENT="$TARGET" uv sync --frozen --link-mode=copy "$@"
echo "Done. To use it:  export UV_PROJECT_ENVIRONMENT=\"$TARGET\""
