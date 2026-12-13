import numpy as np
from scipy import sparse


def _prepare_walk_graph( adjacency: sparse.spmatrix,) \
        -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    """
    Validate a symmetric adjacency matrix and extract sorted CSR arrays and edge keys.
    """

    # Check input validation
    if adjacency.shape[0] != adjacency.shape[1] or (adjacency != adjacency.T).nnz:
        raise ValueError("Walks need a symmetric adjacency, so that no walk gets stuck")


    graph = sparse.csr_matrix(adjacency)
    graph.sort_indices()
    n_nodes = graph.shape[0]
    indptr, indices = graph.indptr, graph.indices
    degree = np.diff(indptr)

    # Take id of non-zero degree vertex to be starting point
    starts = np.flatnonzero(degree > 0)

    if not len(starts):
        raise ValueError("Graph has no edges")

    # Canonical CSR order keeps edge_keys sorted for O(log E) binary-search lookups.
    rows = np.repeat(np.arange(n_nodes, dtype=np.int64), degree)
    edge_keys = rows * n_nodes + indices # Encode each edge by a number
    return indptr, indices, degree, starts, edge_keys


def _sample_second_order_step( previous: np.ndarray, current: np.ndarray, *,
                               indptr: np.ndarray, indices: np.ndarray, degree: np.ndarray,
                               edge_keys: np.ndarray, n_nodes: int, return_weight: float,
                               outward_weight: float, rng: np.random.Generator,) -> np.ndarray:
    """
    Sample one biased second-order transition step for a batch via rejection sampling.
    """
    max_weight = max(return_weight, 1.0, outward_weight)
    next_nodes = np.empty_like(current)
    pending = np.arange(len(current))

    while len(pending):
        curr_pending = current[pending]
        candidates = indices[indptr[curr_pending] + rng.integers(0, degree[curr_pending])]

        keys = previous[pending].astype(np.int64) * n_nodes + candidates
        positions = np.minimum(np.searchsorted(edge_keys, keys), len(edge_keys) - 1)
        has_edge = edge_keys[positions] == keys

        weights = np.full(len(pending), outward_weight)
        weights[has_edge] = 1.0
        weights[candidates == previous[pending]] = return_weight

        accepted = rng.random(len(pending)) * max_weight < weights
        next_nodes[pending[accepted]] = candidates[accepted]
        pending = pending[~accepted]

    return next_nodes


def node2vec_walks(adjacency: sparse.spmatrix,*,
                   num_walks: int, walk_length: int,
                   p: float, q: float,
                   seed: int | np.random.Generator | None = None,) -> np.ndarray:
    """
    Return int32 walks of shape (num_walks * connected_nodes, walk_length).

    Every node with an edge starts num_walks walks. Isolated nodes never appear.
    Second-order steps use rejection sampling: draw a uniform neighbour x of the
    current node, then accept it with probability alpha(previous, x) / max_alpha,
    where alpha is 1/p for a return, 1 for a neighbour of the previous node and
    1/q otherwise. This matches the exact node2vec transition distribution
    without storing a table per edge, which matters on hub-heavy graphs.
    """

    # Check input validation
    if num_walks < 1 or walk_length < 2:
        raise ValueError("num_walks must be >= 1 and walk_length must be >= 2")
    if not (np.isfinite(p) and np.isfinite(q) and p > 0 and q > 0):
        raise ValueError("p and q must be finite and positive")

    indptr, indices, degree, starts, edge_keys = _prepare_walk_graph(adjacency)
    n_nodes = len(degree)
    return_weight, outward_weight = 1.0 / p, 1.0 / q
    rng = np.random.default_rng(seed)

    walks = np.empty((num_walks * len(starts), walk_length), dtype=np.int32)
    for round_index in range(num_walks):
        batch = walks[round_index * len(starts) : (round_index + 1) * len(starts)]
        batch[:, 0] = rng.permutation(starts)
        batch[:, 1] = indices[indptr[batch[:, 0]] + rng.integers(0, degree[batch[:, 0]])]
        for step in range(2, walk_length):
            batch[:, step] = _sample_second_order_step(
                batch[:, step - 2],
                batch[:, step - 1],
                indptr=indptr,
                indices=indices,
                degree=degree,
                edge_keys=edge_keys,
                n_nodes=n_nodes,
                return_weight=return_weight,
                outward_weight=outward_weight,
                rng=rng,
            )
    return walks
