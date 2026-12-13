from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .paper import Paper


@dataclass
class CiteULikeDataset:
    papers: list[Paper]  # papers[i].paper_id == interaction column i
    interactions: sparse.csr_matrix
    text_decode_fallback_ids: tuple[int, ...] = ()  # Zero-based paper IDs
    duplicate_interactions_removed: int = 0
    citations: sparse.csr_matrix | None = None  # Undirected paper-paper; see load_citations
    citation_self_loops_removed: int = 0

    def statistics(self) -> dict:
        n_users, n_items = self.interactions.shape
        total = n_users * n_items
        citation_statistics = {}
        if self.citations is not None:
            citation_statistics = {
                "citation_edges": self.citations.nnz // 2,
                "citation_isolated_papers": int(
                    np.count_nonzero(np.diff(self.citations.indptr) == 0)
                ),
                "citation_self_loops_removed": self.citation_self_loops_removed,
            }
        return {
            "users": n_users,
            "papers": n_items,
            "interactions": self.interactions.nnz,
            "sparsity": 1.0 - self.interactions.nnz / total if total else None,
            "missing_title": sum(not p.title for p in self.papers),
            "missing_abstract": sum(not p.abstract for p in self.papers),
            "missing_text": sum(not p.text for p in self.papers),
            "text_decode_fallback_papers": len(self.text_decode_fallback_ids),
            "duplicate_interactions_removed": self.duplicate_interactions_removed,
            **citation_statistics,
        }