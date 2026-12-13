"""Constants and small checks shared by the split modules."""

import numpy as np
from scipy import sparse

FORMAT_VERSION = 1
PHASES = ("train", "validation", "test")


def binary_csr(value) -> sparse.csr_matrix:
    """
    Canonicalize storage, but reject non-binary or duplicate positive input.
    """
    if not sparse.issparse(value) or value.ndim != 2:
        raise TypeError("Expected a two-dimensional SciPy sparse matrix")
    values = value.tocoo(copy=False).data
    if np.iscomplexobj(values) or not np.all(np.isfinite(values)):
        raise ValueError("Interactions must be finite real binary values")
    if np.any((values != 0) & (values != 1)):
        raise ValueError("Interactions must be binary (0 or 1)")
    result = sparse.csr_matrix(value, dtype=np.float32, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    if np.any(result.data != 1):
        raise ValueError("Duplicate positive coordinates: deduplicate in the loader")
    return result


def source_matrix(dataset):
    return binary_csr(getattr(dataset, "interactions", dataset))


def packed_contains(packed, rows, cols):
    return ((packed[rows, cols // 8] >> (cols % 8)) & 1).astype(bool)


def check_parameters(seed, n_folds, validation_fraction):

    # Check if seed value is valid
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    # Check if n_folds value is valid
    if (
        isinstance(n_folds, (bool, np.bool_))
        or not isinstance(n_folds, (int, np.integer))
        or not 3 <= n_folds <= 127
    ):
        raise ValueError("n_folds must be an integer from 3 to 127")

    # Check if valid_rate is valid
    if not np.isfinite(validation_fraction) or not 0 < validation_fraction < 1 - 1 / n_folds:
        raise ValueError("validation_fraction must be >0 and leave room for training")
