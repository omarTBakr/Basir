"""Start clean: forget every keyframe, catalogue object, remembered sighting, cached detection and memory session,
and delete the keyframe pictures and thumbnails on disk. Cannot be undone.

Kept: phone recordings (datasets/phone_*), the depth cache, phone calibration and pairing, MLflow runs.
Stop the Console first (a running catalogue would write in the middle).

    uv run python scripts/forget.py          # shows what would be deleted
    uv run python scripts/forget.py --yes    # deletes it
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import shutil
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from basir.memory.store import MemoryStore, memory_dsn
from utilities.config import get_settings


def console_running(host: str = "127.0.0.1", port: int = 18000) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def files_in(folder: Path) -> tuple[int, int]:
    files = [p for p in folder.rglob("*") if p.is_file()] if folder.exists() else []
    return len(files), sum(p.stat().st_size for p in files)


def empty_folder(folder: Path) -> None:
    """Remove everything inside `folder`; the folder itself stays."""
    for child in folder.iterdir() if folder.exists() else []:
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


async def run(yes: bool, store: MemoryStore) -> dict[str, int]:
    await store.open()
    try:
        return await (store.forget_all() if yes else store.table_counts())
    finally:
        await store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yes", action="store_true", help="Delete (without it, only show what would go).")
    args = parser.parse_args(argv)
    if args.yes and console_running():
        print("The Console is running on 127.0.0.1:18000: stop it first.", file=sys.stderr)
        return 1
    settings = get_settings()
    store = MemoryStore(memory_dsn(settings), settings.keyframe_path)
    count, size = files_in(store.keyframe_dir)
    counts = asyncio.run(run(args.yes, store))
    verb = "Deleted" if args.yes else "Would delete"
    for table, rows in counts.items():
        print(f"{verb} {rows:>6} rows in {table}")
    print(f"{verb} {count:>6} files ({size / 1e6:.0f} MB) in {store.keyframe_dir}")
    if args.yes:
        empty_folder(store.keyframe_dir)
    else:
        print("Nothing deleted: run again with the yes option to delete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
