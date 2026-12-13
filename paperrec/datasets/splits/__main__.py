"""Create splits: python -m paperrec.datasets.splits data/raw/citeulike-a"""

import argparse
import json
from pathlib import Path

from ..cleans import load_citeulike_a
from .builders import make_folds
from .storage import save_folds


def main():
    parser = argparse.ArgumentParser(
        description="Create CiteULike-a 5-fold train/validation/test splits"
    )
    parser.add_argument("dataset_directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("saved_splits"))
    parser.add_argument("--scenario", choices=("warm", "cold", "both"), default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args()
    dataset = load_citeulike_a(args.dataset_directory)
    scenarios = ("warm", "cold") if args.scenario == "both" else (args.scenario,)
    for scenario in scenarios:
        folds = make_folds(
            dataset.interactions,
            scenario=scenario,
            seed=args.seed,
            validation_fraction=args.validation_fraction,
        )
        save_folds(folds, args.output / scenario, dataset)
        print(json.dumps([fold.statistics() for fold in folds], indent=2))
        del folds


if __name__ == "__main__":
    main()
