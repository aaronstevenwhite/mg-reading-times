"""Plot held-out predictive score differences for the extension models."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REFERENCES = {"gpt2-tenure", "lstm-tenure"}
FAMILY_NAME = {"gpt2": "GPT-2", "lstm": "LSTM"}
FAMILY_COLOR = {"gpt2": "#285c87", "lstm": "#994f36"}
METRIC_ORDER = ("queue", "word", "referent")


def predictor_order(row):
    return next(
        index for index, metric in enumerate(METRIC_ORDER) if metric in row["model"]
    )


def draw(rows, title, output):
    rows = sorted(rows, key=lambda row: (predictor_order(row), row["family"]))
    gains = [float(row["delta_elpd"]) for row in rows]
    errors = [float(row["item_pair_se"]) for row in rows]
    fig, ax = plt.subplots(figsize=(10.3, 4.7), dpi=160)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#9eabb5")
    ax.axvline(0, color="#8293a1", linewidth=1)
    ax.grid(axis="x", linewidth=0.8, color="#e4ebf0")
    ax.set_axisbelow(True)
    for index, (row, gain, error) in enumerate(zip(rows, gains, errors)):
        color = FAMILY_COLOR[row["family"]]
        ax.errorbar(
            gain,
            index,
            xerr=error,
            fmt="o" if row["family"] == "gpt2" else "s",
            color=color,
            markersize=7,
            capsize=3,
            linewidth=2,
        )
        sign = "+" if gain >= 0 else "−"
        ax.annotate(
            f"{sign}{abs(gain):.0f} ± {error:.0f}",
            xy=(gain + error, index),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=11,
        )
    labels = [
        f"{FAMILY_NAME[row['family']]}  {row['label'].removeprefix('Tenure + ')}"
        for row in rows
    ]
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=8)
    extent = max(0, max(g + e for g, e in zip(gains, errors))) - min(
        0, min(g - e for g, e in zip(gains, errors))
    )
    margin = max(25, extent * 0.06)
    ax.set_xlim(
        min(0, *(g - e for g, e in zip(gains, errors))) - margin,
        max(0, *(g + e for g, e in zip(gains, errors))) + 3 * margin,
    )
    ax.set_xlabel("Change in LOO ELPD relative to surprisal + parser-step Tenure")
    fig.suptitle(title, x=0.31, y=0.95, ha="left", fontsize=19, weight="bold")
    fig.text(
        0.31,
        0.073,
        "Bars show one standard error across the 14 item pairs.",
        color="#415563",
        fontsize=11,
    )
    fig.subplots_adjust(left=0.31, right=0.96, top=0.81, bottom=0.22)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def draw_item_holdout(results, output):
    with (results / "comparison.csv").open() as handle:
        summary = next(csv.DictReader(handle))
    word_path = results / f"{summary['model']}.npz"
    steps_path = results / f"{summary['reference']}.npz"
    with np.load(word_path) as word, np.load(steps_path) as parser_steps:
        if not np.array_equal(word["item"], parser_steps["item"]):
            raise ValueError("Item holdout predictions must be paired.")
        by_item = np.bincount(word["item"], weights=word["elpd"] - parser_steps["elpd"])
    total = float(summary["delta_elpd"])
    se = float(summary["item_pair_se"])
    fig, ax = plt.subplots(figsize=(9.8, 4.3), dpi=160)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9eabb5")
    ax.yaxis.grid(True, color="#e4ebf0")
    ax.set_axisbelow(True)
    ax.axhline(0, color="#8293a1", linewidth=1)
    index = np.arange(len(by_item))
    ax.bar(
        index, by_item, color=np.where(by_item >= 0, "#285c87", "#994f36"), width=0.64
    )
    ax.set_xticks(index, [str(item + 25) for item in index])
    ax.set_xlabel("Held-out item pair")
    ax.set_ylabel("ELPD difference")
    fig.suptitle(
        "Which Tenure predicts unseen sentences?",
        x=0.14,
        y=0.96,
        ha="left",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.14,
        0.075,
        f"GPT-2 with intervening words vs parser steps  {total:+.0f} ± {se:.0f} SE total",
        fontsize=11,
        color="#415563",
    )
    fig.subplots_adjust(left=0.14, right=0.96, top=0.79, bottom=0.23)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("comparison", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--holdout", type=Path, help="Folder with item-pair scores.")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.comparison.open() as handle:
        rows = [row for row in csv.DictReader(handle) if row["reference"] in REFERENCES]
    draw(
        [row for row in rows if not row["label"].startswith("Tenure + ")],
        "Replacing parser-step Tenure",
        args.output / "replace-tenure.png",
    )
    draw(
        [row for row in rows if row["label"].startswith("Tenure + ")],
        "Adding predictors to parser-step Tenure",
        args.output / "add-to-tenure.png",
    )
    if args.holdout:
        draw_item_holdout(args.holdout, args.output / "item-holdout.png")
