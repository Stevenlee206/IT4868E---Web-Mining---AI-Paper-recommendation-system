from itertools import pairwise
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ResidualMode = Literal["add", "concat"]

def _to_torch_sparse(matrix) -> torch.Tensor:
    coo = matrix.tocoo()
    return torch.sparse_coo_tensor(
        torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64)),
        torch.from_numpy(coo.data.astype(np.float32)),
        coo.shape,
        check_invariants=True,
    ).coalesce()


class GCN(nn.Module):
    """
    Stack of H' = A H W layers, with L2-normalized output; A may be asymmetric.
    residual="add" feeds H + A H to each layer; residual="concat" feeds [H, A H].
    normalize_propagated=True L2-normalizes each row of A H first.
    """

    def __init__( self, input_size : int , hidden_size : int,
                  output_size : int, num_layers : int, dropout : float,
                  residual: ResidualMode | None = None,
                  normalize_propagated: bool =False,):

        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        sizes = [input_size] + [hidden_size] * (num_layers - 1) + [output_size]
        width = 2 if residual == "concat" else 1
        self.layers = nn.ModuleList(nn.Linear(width * a, b) for a, b in pairwise(sizes))
        self.dropout = dropout
        self.residual = residual
        self.normalize_propagated = normalize_propagated

    def forward(self, features: torch.Tensor, propagation: torch.Tensor)-> torch.Tensor:
        hidden = features
        for index, layer in enumerate(self.layers):
            hidden = F.dropout(hidden, self.dropout, self.training)
            propagated = torch.sparse.mm(propagation, hidden)
            if self.normalize_propagated:
                propagated = F.normalize(propagated, dim=1)
            if self.residual == "add":
                propagated = hidden + propagated
            elif self.residual == "concat":
                propagated = torch.cat((hidden, propagated), dim=1)
            hidden = layer(propagated)
            if index < len(self.layers) - 1:
                hidden = F.relu(hidden)
        return F.normalize(hidden, dim=1)


def ranking_loss(positive, negative, *, loss, margin, scale):
    """Loss on cosine scores with shapes (batch,) and (batch, negatives).

    margin: mean of max(0, margin - positive + negative). bce: cross-entropy on
    scale * cosine, with positives labelled 1 and negatives labelled 0.
    """
    if loss == "margin":
        return F.relu(margin - positive.unsqueeze(1) + negative).mean()
    return F.binary_cross_entropy_with_logits(
        scale * positive, torch.ones_like(positive)
    ) + F.binary_cross_entropy_with_logits(scale * negative, torch.zeros_like(negative))
