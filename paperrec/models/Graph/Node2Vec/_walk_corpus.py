import numpy as np


class _WalkCorpus:
    """
    Re-iterable corpus; gensim scans it once per epoch plus once for vocabulary.
    """

    def __init__(self, walks : np.ndarray):
        self.walks = walks

    def __iter__(self):
        for walk in self.walks:
            yield walk.tolist()

