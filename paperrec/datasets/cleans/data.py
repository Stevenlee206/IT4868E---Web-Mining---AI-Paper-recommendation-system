"""CiteULike-a loader for https://github.com/js05212/citeulike-a.

Requires Python 3.10+, NumPy, and SciPy. Interactions are binary float32 CSR.
Valid UTF-8 text is recovered per CSV field; undecodable fields are preserved
using Latin-1 and reported. This cannot reconstruct corrupted source text.
"""
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse

from ..dataset_classes import CiteULikeDataset
from .domain_loaders import _load_interactions, _load_papers
from .low_level_helpers import _build_binary_csr, _read_adjacency_list


def load_citations(path: str | Path, n_items: int) -> tuple[sparse.csr_matrix, int]:
    """
    Read citations.dat as (binary symmetric CSR without self-loops, loops removed).
    """
    resolved_path = Path(path).expanduser()
    row_ids, col_ids, _ = _read_adjacency_list(
        resolved_path, n_cols=n_items, expected_rows=n_items
    )

    is_loop = row_ids == col_ids
    self_loops = int(np.count_nonzero(is_loop))
    mat = _build_binary_csr(row_ids[~is_loop], col_ids[~is_loop], shape=(n_items, n_items))

    if (mat != mat.T).nnz:
        raise ValueError("citations.dat must be symmetric")
    return mat, self_loops


def load_citeulike_a(directory: str | Path) -> CiteULikeDataset:
    """
    Load the CiteULike-a dataset (papers, user interactions, and optional citations).
    """
    root = Path(directory).expanduser()

    papers, fallback_ids = _load_papers(root / "raw-data.csv")
    n_items = len(papers)

    interactions, duplicate_interactions = _load_interactions(root / "users.dat", n_items)

    if fallback_ids:
        warnings.warn(
            f"{len(fallback_ids)} papers have text fields that could not be decoded "
            "as UTF-8. These fields were preserved using Latin-1; inspect "
            "dataset.text_decode_fallback_ids before using the text.",
            UnicodeWarning,
            stacklevel=2,
        )

    citations, self_loops = None, 0
    citations_path = root / "citations.dat"
    if citations_path.exists():
        citations, self_loops = load_citations(citations_path, n_items)

    return CiteULikeDataset(
        papers=papers,
        interactions=interactions,
        text_decode_fallback_ids=fallback_ids,
        duplicate_interactions_removed=duplicate_interactions,
        citations=citations,
        citation_self_loops_removed=self_loops,
    )


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Path to the cloned dataset folder")
    args = parser.parse_args()
    dataset = load_citeulike_a(args.directory)
    print(json.dumps(dataset.statistics(), indent=2))
