"""Command-line arguments shared by the experiment scripts."""

from pathlib import Path


def add_data_args(parser):
    """Where to read the dataset and the saved splits."""
    parser.add_argument("--data", type=Path, default=Path("data/raw/citeulike-a"))
    parser.add_argument("--splits", type=Path, default=Path("artifacts/splits"))


def add_run_args(parser, *, output=None):
    """Arguments of a full run. --output is required when there is no default."""
    add_data_args(parser)
    parser.add_argument("--scenario", choices=("warm", "cold", "both"), default="both")
    parser.add_argument("--partition", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", type=Path, default=output, required=output is None)


def selected_scenarios(scenario):
    """Expand the --scenario value."""
    return ("warm", "cold") if scenario == "both" else (scenario,)


def require_empty_outputs(parser, output, scenarios):
    """Stop before any work if a scenario's output directory already has files."""
    for scenario in scenarios:
        destination = output / scenario
        if destination.exists() and any(destination.iterdir()):
            parser.error(f"Choose a new or empty output directory: {destination}")
