"""Image fingerprints: exact digests for identity, perceptual hashes for near-duplicate search."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: str | Path, hash_size: int = 8) -> int:
    """Difference hash: compares adjacent pixels of a small grayscale thumbnail.

    Robust to re-encoding and resizing, so charts that differ only in file bytes get the same or a
    close hash. Returns a `hash_size * hash_size`-bit integer.
    """
    with Image.open(path) as im:
        small = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        px = small.tobytes()  # one byte per pixel in mode L
    bits = 0
    for row in range(hash_size):
        for col in range(hash_size):
            left = px[row * (hash_size + 1) + col]
            right = px[row * (hash_size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()
