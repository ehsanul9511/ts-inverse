"""Writable locations shared by workers and optional reconstruction metrics."""
import os
from pathlib import Path


def cache_dir(name):
    root = os.getenv("TS_OUTPUT_DIR") or Path(__file__).resolve().parents[2] / "outputs"
    path = Path(root).expanduser().resolve() / "cache" / name
    path.mkdir(parents=True, exist_ok=True)
    return path
