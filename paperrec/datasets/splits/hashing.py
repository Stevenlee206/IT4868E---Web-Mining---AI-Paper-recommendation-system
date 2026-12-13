"""Content hashes used to verify saved datasets and splits."""

import hashlib
import json

import numpy as np

from .common import binary_csr, source_matrix


def _hash_array(digest, value, dtype):
    array = np.asarray(value, dtype=dtype, order="C")
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())


def _hash_matrix(digest, matrix):
    matrix = binary_csr(matrix)
    _hash_array(digest, matrix.shape, "<i8")
    _hash_array(digest, matrix.indptr, "<i8")
    _hash_array(digest, matrix.indices, "<i8")
    _hash_array(digest, matrix.data, "<f4")


def dataset_fingerprint(dataset) -> str:
    """
    Hash dataset content and ID order for saved-split validation.

    When given the dataset object, hashes ordered paper IDs and text as well as
    the matrix. When given just a matrix, checks only that matrix and its order.
    Use the same input kind when saving and loading.
    """
    digest = hashlib.sha256(b"citeulike-dataset-v1")
    _hash_matrix(digest, source_matrix(dataset))
    papers = getattr(dataset, "papers", None)
    digest.update(b"with-papers" if papers is not None else b"matrix-only")
    if papers is not None:
        for paper in papers:
            payload = json.dumps(
                [int(paper.paper_id), paper.title, paper.abstract],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            digest.update(len(payload).to_bytes(8, "little"))
            digest.update(payload)
    return digest.hexdigest()
