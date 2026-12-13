import numpy as np

from ....utils import normalize_rows
from ...feature_base import _FeatureRecommender


class Specter2Recommender(_FeatureRecommender):
    """
    Raw SPECTER2 reference: shows what the GCN adds beyond the features.
    """

    def __init__(self, features, *, seed=42):
        super().__init__(seed=seed)
        self.features = features

    def get_config(self):
        return {
            **super().get_config(),
            "method": "specter2",
            "feature_shape": list(self.features.shape),
        }

    def _fit(self):
        self.embeddings_ = normalize_rows(np.asarray(self.features, dtype=np.float32))
