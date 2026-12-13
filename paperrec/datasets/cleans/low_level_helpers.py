from pathlib import Path

import numpy as np
from scipy import sparse


def _decode_text(value: str | None) -> tuple[str, bool]:
    """
    Recover UTF-8 from a lossless Latin-1 CSV read, if valid.
    """
    raw = (value or "").encode("latin-1")
    try:
        return raw.decode("utf-8").strip(), False
    except UnicodeDecodeError:
        return raw.decode("latin-1").strip(), True

def _read_adjacency_list( path: Path, n_cols: int,
                          *, expected_rows: int | None = None,) \
                          -> tuple[np.ndarray, np.ndarray, int]:
    """
    Parse a zero-based adjacency-list .dat file ('count id_1 id_2 ...').
    """
    rows: list[int] = []
    cols: list[int] = []
    n_rows = 0
    file_label = path.name

    with path.open(encoding="utf-8") as f:
        for row_id, line in enumerate(f):
            n_rows += 1
            try:
                values = [int(token) for token in line.split()]
            except ValueError as exc:
                raise ValueError(f"Non-integer value on {file_label} line {n_rows}") from exc
            if not values:
                raise ValueError(f"Blank row on {file_label} line {n_rows}; use '0'")

            count, *neighbours = values
            if count < 0 or count != len(neighbours):
                raise ValueError(f"Invalid neighbour count on {file_label} line {n_rows}")
            if any(col < 0 or col >= n_cols for col in neighbours):
                raise ValueError(f"ID out of range on {file_label} line {n_rows}")

            rows.extend([row_id] * count)
            cols.extend(neighbours)

    if expected_rows is not None and n_rows != expected_rows:
        raise ValueError(f"{file_label} has {n_rows} rows for {expected_rows} expected entries")
    if n_rows == 0:
        raise ValueError(f"{file_label} contains no records")
    # Output is table of coordinates of cells with the value 1
    return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64), n_rows

def _build_binary_csr( row_ids: np.ndarray, col_ids: np.ndarray,
                      shape: tuple[int, int],) -> sparse.csr_matrix:
    """
    Build a canonical binary float32 CSR matrix with deduplicated entries.
    """
    mat = sparse.csr_matrix(
        (np.ones(len(row_ids), dtype=np.float32), (row_ids, col_ids)),
        shape=shape,
        dtype=np.float32,
    )
    mat.sum_duplicates()
    mat.data.fill(1.0)
    mat.sort_indices()
    return mat