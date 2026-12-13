import csv
from pathlib import Path

from scipy import sparse

from ..dataset_classes import Paper
from .low_level_helpers import _build_binary_csr, _decode_text, _read_adjacency_list


def _parse_paper_row(row: dict[str, str | None], record_no: int) -> tuple[Paper, bool]:
    """
    Validate and decode a single CSV record from raw-data.csv.
    """
    if None in row or any(value is None for value in row.values()):
        raise ValueError(f"Malformed CSV record {record_no}")
    try:
        item_id = int(row["doc.id"]) - 1  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid doc.id in CSV record {record_no}") from exc

    if item_id < 0:
        raise ValueError(f"doc.id must be positive in CSV record {record_no}")

    title, title_fallback = _decode_text(row.get("raw.title"))
    if not title:
        title, title_fallback = _decode_text(row.get("title"))

    abstract, abstract_fallback = _decode_text(row.get("raw.abstract"))
    if not abstract:
        abstract, abstract_fallback = _decode_text(row.get("abstract"))

    return Paper(paper_id=item_id, title=title, abstract=abstract), (title_fallback or abstract_fallback)

def _load_papers(path: Path) -> tuple[list[Paper], tuple[int, ...]]:
    """
    Load and validate paper metadata from raw-data.csv in 0-based ID order.
    """
    papers_by_id: dict[int, Paper] = {}
    fallback_ids: list[int] = []

    with path.open(encoding="latin-1", newline="") as f:
        reader = csv.DictReader(f)
        headers = set(reader.fieldnames or [])
        if (
            "doc.id" not in headers
            or not headers.intersection({"raw.title", "title"})
            or not headers.intersection({"raw.abstract", "abstract"})
        ):
            raise ValueError("raw-data.csv is missing required ID or text columns")

        for record_no, row in enumerate(reader, start=1):
            paper, used_fallback = _parse_paper_row(row, record_no)
            if paper.paper_id in papers_by_id:
                raise ValueError(f"Duplicate doc.id: {paper.paper_id + 1}")
            papers_by_id[paper.paper_id] = paper
            if used_fallback:
                fallback_ids.append(paper.paper_id)

    if not papers_by_id:
        raise ValueError("raw-data.csv contains no papers")

    n_items = len(papers_by_id)
    if set(papers_by_id) != set(range(n_items)):
        raise ValueError("doc.id values must be contiguous from 1 to the paper count")

    papers = [papers_by_id[i] for i in range(n_items)]
    return papers, tuple(sorted(fallback_ids))

def _load_interactions(path: Path, n_items: int) -> tuple[sparse.csr_matrix, int]:
    """
    Load users.dat into a binary user-item CSR matrix and count duplicate entries.
    """
    row_ids, col_ids, n_users = _read_adjacency_list(path, n_cols=n_items)
    mat = _build_binary_csr(row_ids, col_ids, shape=(n_users, n_items))
    duplicate_count = len(row_ids) - mat.nnz
    return mat, duplicate_count