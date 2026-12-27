"""Restrict file access to the data directory and support Unicode image paths."""

from pathlib import Path
import json
import uuid
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data"
ROOT.mkdir(exist_ok=True)


def uid():
    """Generate a unique identifier for a persisted project item.

    Use the hexadecimal identifier in data folder names and API responses.
    The identifier carries no camera index or ordering information.
    """
    return uuid.uuid4().hex


def path(name):
    """Resolve a data path and reject access outside the project data directory.

    Resolve relative names under ROOT before any read, write, or deletion.
    Reject traversal and the data root itself to protect unrelated files.
    """
    p = (ROOT / name).resolve()
    if not p.is_relative_to(ROOT.resolve()) or p == ROOT.resolve():
        raise ValueError("Invalid data path")
    return p


def write_json(p, data):
    """Write JSON atomically so interrupted saves do not corrupt existing data.

    Serialize finite JSON values to a sibling temporary file first, then
    replace the destination only after the complete write succeeds.
    """
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(p)


def read_image(content):
    """Decode uploaded image bytes and enforce the supported image size.

    Accept encoded file bytes and return a BGR NumPy image.
    Reject decoding failures and unexpectedly large uploads early.
    """
    a = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError("Cannot decode image")
    if a.shape[0] * a.shape[1] > 20_000_000:
        raise ValueError("Image exceeds 20 megapixels")
    return a


def save_image(p, a):
    """Save an image using a path that supports Unicode filenames.

    Encode according to the destination suffix, then write bytes through
    NumPy so Windows paths containing non-ASCII characters remain usable.
    """
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(p.suffix, a)[1].tofile(str(p))
