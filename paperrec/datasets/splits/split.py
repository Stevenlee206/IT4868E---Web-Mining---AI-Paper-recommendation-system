"""
One outer fold: the data and the queries on it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from .common import FORMAT_VERSION, PHASES
from .hashing import _hash_array, _hash_matrix
from .validation import validate_split


@dataclass
class Split:
    train: sparse.csr_matrix
    validation: sparse.csr_matrix
    test: sparse.csr_matrix
    train_items: np.ndarray
    validation_items: np.ndarray  # cold: exact pool; warm: eligible-item universe
    test_items: np.ndarray  # warm: use candidate_items(user), not this alone
    scenario: str
    seed: int
    fold: int  # zero-based outer TEST fold
    n_folds: int
    validation_fraction: float  # relative to ORIGINAL eligible population
    validation_candidates_packed: np.ndarray | None = None
    test_candidates_packed: np.ndarray | None = None

    def pair_mask(self, phase: str, users=None) -> np.ndarray:
        """
        Boolean [selected_users, all_items] mask; request user batches.

        True means this PAIR belongs to the selected partition, irrespective
        of whether its observed label is 0 or 1. Cold masks select columns.
        """
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}")
        n_users, n_items = self.train.shape
        if users is None:
            users = np.arange(n_users)
        else:
            users = np.atleast_1d(users)
            if users.ndim != 1 or not np.issubdtype(users.dtype, np.integer):
                raise ValueError("users must be a one-dimensional integer index array")
            if np.any((users < 0) | (users >= n_users)):
                raise ValueError("User ID out of range")
        if self.scenario == "cold":
            mask = np.zeros(n_items, dtype=bool)
            mask[getattr(self, f"{phase}_items")] = True
            return np.broadcast_to(mask, (len(users), n_items)).copy()
        if phase == "train":
            packed = self.validation_candidates_packed[users] | self.test_candidates_packed[users]
            return ~np.unpackbits(packed, axis=1, count=n_items, bitorder="little").astype(bool)
        packed = getattr(self, f"{phase}_candidates_packed")[users]
        return np.unpackbits(packed, axis=1, count=n_items, bitorder="little").astype(bool)

    def candidate_items(self, user: int, phase: str = "test") -> np.ndarray:
        """Full ranking candidates (positive and zero pairs), in global ID order."""
        if phase not in ("validation", "test"):
            raise ValueError("Ranking phase must be validation or test")
        return np.flatnonzero(self.pair_mask(phase, [user])[0])

    def evaluation_users(self, phase: str = "test") -> np.ndarray:
        """Users with >=1 training save and >=1 positive target for this phase."""
        if phase not in ("validation", "test"):
            raise ValueError("Evaluation phase must be validation or test")
        has_history = np.diff(self.train.indptr) > 0
        has_target = np.diff(getattr(self, phase).indptr) > 0
        return np.flatnonzero(has_history & has_target)

    def statistics(self) -> dict:
        result = {"scenario": self.scenario, "fold": self.fold, "shape": list(self.train.shape)}
        has_history = np.diff(self.train.indptr) > 0
        for phase in PHASES:
            matrix = getattr(self, phase)
            result[f"{phase}_interactions"] = int(matrix.nnz)
            if phase != "train":
                has_target = np.diff(matrix.indptr) > 0
                result[f"{phase}_evaluated_users"] = int(np.count_nonzero(has_history & has_target))
                result[f"{phase}_users_without_targets"] = int(np.count_nonzero(~has_target))
                result[f"{phase}_target_users_without_history"] = int(
                    np.count_nonzero(has_target & ~has_history)
                )
        return result

    def validate(self, original):
        validate_split(self, original)

    def _metadata(self):
        return {
            "format_version": FORMAT_VERSION,
            "scenario": self.scenario,
            "seed": int(self.seed),
            "fold": int(self.fold),
            "n_folds": int(self.n_folds),
            "validation_fraction": float(self.validation_fraction),
            **{f"{p}_items": getattr(self, f"{p}_items").tolist() for p in PHASES},
        }

    def fingerprint(self) -> str:
        digest = hashlib.sha256(json.dumps(self._metadata(), sort_keys=True).encode())
        for phase in PHASES:
            _hash_matrix(digest, getattr(self, phase))
        for packed in (self.validation_candidates_packed, self.test_candidates_packed):
            digest.update(b"none" if packed is None else b"packed")
            if packed is not None:
                _hash_array(digest, packed, "u1")
        return digest.hexdigest()

    def save(self, directory, dataset_fingerprint: str):
        """Save to a new/empty directory; never silently overwrite old splits."""
        directory = Path(directory)
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Refusing to overwrite nonempty directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        for phase in PHASES:
            sparse.save_npz(directory / f"{phase}.npz", getattr(self, phase))
        if self.scenario == "warm":
            np.savez_compressed(
                directory / "candidates.npz",
                validation=self.validation_candidates_packed,
                test=self.test_candidates_packed,
            )
        metadata = self._metadata()
        metadata.update(
            dataset_fingerprint=dataset_fingerprint, split_fingerprint=self.fingerprint()
        )
        (directory / "split.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
