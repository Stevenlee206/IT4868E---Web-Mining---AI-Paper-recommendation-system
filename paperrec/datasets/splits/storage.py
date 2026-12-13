"""Save and load splits on disk."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .common import FORMAT_VERSION, PHASES, source_matrix
from .hashing import dataset_fingerprint
from .split import Split
from .validation import validate_folds


def _load_split(directory, original, expected_dataset_fingerprint):
    directory = Path(directory)
    metadata = json.loads((directory / "split.json").read_text(encoding="utf-8"))
    if metadata["format_version"] != FORMAT_VERSION:
        raise ValueError("Unsupported split format; regenerate using this module")
    if metadata["dataset_fingerprint"] != expected_dataset_fingerprint:
        raise ValueError("Saved split belongs to a different dataset, text or ID order")
    vp = tp = None
    if metadata["scenario"] == "warm":
        with np.load(directory / "candidates.npz", allow_pickle=False) as data:
            vp, tp = data["validation"], data["test"]
    result = Split(
        *(sparse.load_npz(directory / f"{phase}.npz") for phase in PHASES),
        *(np.asarray(metadata[f"{phase}_items"], dtype=np.int64) for phase in PHASES),
        *(metadata[key] for key in ("scenario", "seed", "fold", "n_folds", "validation_fraction")),
        vp,
        tp,
    )
    result.validate(original)
    if result.fingerprint() != metadata["split_fingerprint"]:
        raise ValueError("Saved split checksum mismatch")
    return result


def load_split(directory, dataset) -> Split:
    return _load_split(directory, source_matrix(dataset), dataset_fingerprint(dataset))


def save_folds(folds, directory, dataset):
    """Save one scenario's folds; dataset may be a dataset object or a matrix."""
    validate_folds(folds, dataset)
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    fingerprint = dataset_fingerprint(dataset)
    for fold in folds:
        fold.save(directory / f"fold_{fold.fold}", fingerprint)
    manifest = {
        "format_version": FORMAT_VERSION,
        "n_folds": len(folds),
        "dataset_fingerprint": fingerprint,
        "split_fingerprints": [fold.fingerprint() for fold in folds],
    }
    (directory / "cv.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_folds(directory, dataset) -> list[Split]:
    directory = Path(directory)
    manifest = json.loads((directory / "cv.json").read_text(encoding="utf-8"))
    fingerprint = dataset_fingerprint(dataset)
    if manifest["format_version"] != FORMAT_VERSION:
        raise ValueError("Unsupported CV format")
    if manifest["dataset_fingerprint"] != fingerprint:
        raise ValueError("Saved CV belongs to a different dataset, text or ID order")
    original = source_matrix(dataset)
    folds = [
        _load_split(directory / f"fold_{i}", original, fingerprint)
        for i in range(manifest["n_folds"])
    ]
    validate_folds(folds, original, validate_individual=False)
    if [fold.fingerprint() for fold in folds] != manifest["split_fingerprints"]:
        raise ValueError("Cross-validation manifest checksum mismatch")
    return folds
