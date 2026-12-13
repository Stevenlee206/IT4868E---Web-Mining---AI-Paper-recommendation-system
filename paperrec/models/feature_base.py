"""Base class for models that represent each paper with an embedding."""

import numpy as np

from .base import Recommender


class _FeatureRecommender(Recommender):
    """Rank by cosine similarity to the normalized mean of saved paper embeddings."""

    def score(self, profile, user_index=None):
        if not self._fitted:
            raise RuntimeError("Call fit() before score()")
        centroid = self.embeddings_[self._item_ids(profile)].sum(axis=0)
        length = np.linalg.norm(centroid)
        if length:
            centroid /= length
        return self.embeddings_ @ centroid
