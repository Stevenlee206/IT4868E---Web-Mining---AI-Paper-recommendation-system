"""Small helpers shared across the package."""

import hashlib
import json

import numpy as np


def json_hash(value) -> str:
    """SHA-256 of a JSON value; used to name and verify feature caches."""
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row, leaving all-zero rows unchanged."""
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(lengths > 0, lengths, 1)
