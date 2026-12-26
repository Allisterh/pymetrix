"""Shared by tests/test_replication_*.py: the replication gallery's helper (examples/replications/gallery.py), which
holds each paper's published numbers, and the comparison the notebooks print."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "examples" / "replications"

_spec = importlib.util.spec_from_file_location("replication_gallery", FOLDER / "gallery.py")
gallery = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gallery)


def compare(name: str, ours: dict):
    """The published values of replication ``name`` beside ``ours``: a frame with the column ``difference``."""
    return gallery.compare(gallery.published(name)["values"], ours)
