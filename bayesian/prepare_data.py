"""Prepare data for the Bayesian reading-time analysis."""

import argparse
from pathlib import Path

from bayesian.reading_time_design import prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("parsed", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--released-tenure", action="store_true")
    parser.add_argument(
        "--metric",
        action="append",
        help="Predictor name in the parsed JSON. Repeat for multiple predictors.",
    )
    args = parser.parse_args()
    metrics = tuple(args.metric) if args.metric else ("visits", "excess")
    prepare(
        args.inputs, args.parsed, args.output_directory, args.released_tenure, metrics
    )
