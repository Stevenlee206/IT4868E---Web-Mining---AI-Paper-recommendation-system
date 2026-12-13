"""Reproducible CiteULike-a cross-validation (Python 3.10+, NumPy, SciPy).

Protocol: Wang & Blei (KDD 2011), Section 4, with an INNER validation holdout.
https://www.cs.columbia.edu/~blei/papers/WangBlei2011.pdf

* Warm: stratify each article's positive AND zero user-item pairs over five
  outer folds. Articles with <5 saves stay in training in every fold.
* Cold: split ALL article IDs into five outer folds; hold out whole columns.
* In outer fold f, test=f. Draw validation only from the other four folds.
  validation_fraction=0.1 means 10% of the original eligible population,
  i.e. 12.5% of the outer-training population. This aims for 70/10/20,
  NOT 60/20/20. Rounding, rare items and item popularity affect actual counts.
* The paper describes 80/20 train/test CV. Our added validation stage is an
  extension, not a claim of exact reproduction of its published scores.

IMPORTANT: train/validation/test contain ONLY positive saves. In warm mode,
use split.pair_mask('train', users) to mask a pairwise/dense training loss or
restrict negative sampling. Merely treating every zero in split.train as a
training negative does NOT implement this masked-pair protocol. In cold mode,
fit collaborative parameters only on split.train[:, split.train_items].
Validation labels are for selection/early stopping; test labels only for final
evaluation. No automatic refit on train+validation is performed.

Rank only split.candidate_items(user, 'validation'/'test'). These pools include
zero/unobserved pairs, NOT just the held-out positives. All users and item IDs
are retained. Evaluate users returned by split.evaluation_users(phase); report
skips via split.statistics(). Empty-history users are not repaired using labels.

For strict inductive cold-start text features, fit learned preprocessing on
train_items and transform validation/test content. Precomputed corpus-wide
features imply a different, transductive content assumption; report that choice.

Example:
    from paperrec.datasets import load_citeulike_a
    from paperrec.datasets.splits import make_folds, save_folds, load_folds
    dataset = load_citeulike_a('citeulike-a')
    for scenario in ('warm', 'cold'):
        folds = make_folds(dataset.interactions, scenario=scenario, seed=42)
        save_folds(folds, f'saved_splits/{scenario}', dataset)
    folds = load_folds('saved_splits/cold', dataset)

CLI (from the project root):
    python -m paperrec.datasets.splits data/raw/citeulike-a --output artifacts/splits

Warm masks are bit-packed: about 24 MB per split at 5,551 x 16,980.
Construction also uses a temporary one-byte-per-pair array (~94 MB).
"""

from .builders import make_folds
from .hashing import _hash_matrix, dataset_fingerprint
from .split import Split
from .storage import load_folds, load_split, save_folds
from .validation import validate_folds

__all__ = [
    "Split",
    "_hash_matrix",
    "dataset_fingerprint",
    "load_folds",
    "load_split",
    "make_folds",
    "save_folds",
    "validate_folds",
]
