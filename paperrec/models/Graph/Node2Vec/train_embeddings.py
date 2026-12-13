import numpy as np

from ._walk_corpus import _WalkCorpus


def train_embeddings(walks, n_nodes, *, dimensions,
                     window, negative, epochs, workers, seed) -> tuple[np.ndarray, np.ndarray]:
    """
    Train skip-gram; return (embeddings by node ID, mask of nodes that have one).
    """
    from gensim.models import Word2Vec

    model = Word2Vec(
        sentences=_WalkCorpus(walks),
        vector_size=dimensions,
        window=window,
        min_count=0,
        sg=1,
        hs=0,
        negative=negative,
        sample=0,  # Hubs are structure here, not stop words.
        epochs=epochs,
        workers=workers,
        seed=seed,
    )
    # Tokens are integers, so read key_to_index: wv[int] would mean a vocabulary row.

    nodes = np.fromiter(model.wv.key_to_index.keys(), dtype=np.int64)
    positions = np.fromiter(model.wv.key_to_index.values(), dtype=np.int64)
    embeddings = np.zeros((n_nodes, dimensions), dtype=np.float32)
    embeddings[nodes] = model.wv.vectors[positions]
    has_embedding = np.zeros(n_nodes, dtype=bool)
    has_embedding[nodes] = True
    return embeddings, has_embedding
