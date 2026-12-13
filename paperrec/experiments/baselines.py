"""Run fixed lexical baselines on the saved warm/cold folds.

Example: python -m paperrec.experiments.baselines --scenario both --output results/lexical-validation
"""

import argparse
from functools import partial
from pathlib import Path

from ..datasets import load_citeulike_a
from ..datasets.splits import load_folds
from ..evaluations import run_experiment
from ..models import BM25Recommender, TfidfRecommender
from .cli import add_run_args, require_empty_outputs, selected_scenarios


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_args(parser)
    parser.add_argument("--cache-root", type=Path, default=Path("artifacts/features"))
    parser.add_argument(
        "--no-cache", action="store_true", help="Recompute without reading/writing caches"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-df", type=int, default=1)
    parser.add_argument("--max-df", type=float, default=1.0)
    parser.add_argument("--sublinear-tf", action="store_true")
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    args = parser.parse_args(argv)
    scenarios = selected_scenarios(args.scenario)
    require_empty_outputs(parser, args.output, scenarios)
    common = {
        "seed": args.seed,
        "cache_root": None if args.no_cache else args.cache_root,
        "min_df": args.min_df,
        "max_df": args.max_df,
    }
    models = {
        "tfidf": partial(TfidfRecommender, sublinear_tf=args.sublinear_tf, **common),
        "bm25": partial(BM25Recommender, k1=args.k1, b=args.b, **common),
    }
    # Check constructor settings before loading the full dataset or writing results.
    for factory in models.values():
        factory()
    dataset = load_citeulike_a(args.data)
    for scenario in scenarios:
        print(f"Evaluating {scenario} {args.partition}: TF-IDF and BM25", flush=True)
        folds = load_folds(args.splits / scenario, dataset)
        report = run_experiment(
            dataset, folds, models, args.output / scenario, partition=args.partition
        )
        for name, result in report["models"].items():
            scores = result["aggregate"]
            print(
                f"{scenario} {name}: Recall@20={scores['recall@20']['mean']:.4f}, "
                f"NDCG@20={scores['ndcg@20']['mean']:.4f}",
                flush=True,
            )
        del folds


if __name__ == "__main__":
    main()
