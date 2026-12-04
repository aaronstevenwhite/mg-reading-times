"""Compare the extension fits on the same word-level folds as the replication."""

import argparse
import csv
from pathlib import Path

import numpy as np

from bayesian.loo_scores import delta, read_loo

from .run import CONFIG, read_models

FIELDS = (
    "model",
    "label",
    "family",
    "reference",
    "delta_elpd",
    "reader_se",
    "item_pair_se",
    "elpd",
    "refits",
    "max_rhat",
)


def comparison(tag, label, family, reference, fitted, baseline, items):
    score, reader, report, refits = fitted
    reference_score, reference_reader, _, _ = baseline
    if not np.array_equal(reader, reference_reader) or len(items) != len(reader):
        raise ValueError("The compared models must hold out the same rows.")
    gain, reader_se = delta(score, reference_score, reader)
    _, item_se = delta(score, reference_score, items)
    return {
        "model": tag,
        "label": label,
        "family": family,
        "reference": reference,
        "delta_elpd": gain,
        "reader_se": reader_se,
        "item_pair_se": item_se,
        "elpd": float(score.sum()),
        "refits": refits,
        "max_rhat": max(value["rhat_max"] for value in report["diagnostics"].values()),
    }


def summarize(results, reference, items, config):
    specs = read_models(config)
    reference_ids = {spec.reference for spec in specs.values()}
    baseline = {tag: read_loo(reference, tag) for tag in reference_ids}
    empirical = {tag: read_loo(results, tag) for tag in specs}
    summaries = [
        comparison(
            tag,
            spec.label,
            spec.family,
            spec.reference,
            empirical[tag],
            baseline[spec.reference],
            items,
        )
        for tag, spec in specs.items()
    ]
    for family in ("gpt2", "lstm"):
        referent, word = f"{family}-referent_clock", f"{family}-word_clock"
        if referent in empirical and word in empirical:
            summaries.append(
                comparison(
                    referent,
                    "Intervening referents",
                    family,
                    word,
                    empirical[referent],
                    empirical[word],
                    items,
                )
            )
    return summaries


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("results", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument(
        "items", type=Path, help="Compressed item-pair index per response row."
    )
    cli.add_argument("--config", type=Path, default=CONFIG)
    args = cli.parse_args()
    with np.load(args.items) as table:
        rows = summarize(args.results, args.reference, table["item_pair"], args.config)
    with (args.results / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
