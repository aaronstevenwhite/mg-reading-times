"""Summarize Bayesian LOO scores and regenerate the comparison plots."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bayesian.loo_scores import delta, read_loo


MODELS = {
    "gpt2-controls": "Controls only",
    "gpt2-surprisal": "GPT-2",
    "gpt2-tenure": "GPT-2 + Tenure",
    "lstm-surprisal": "LSTM",
    "lstm-tenure": "LSTM + Tenure",
    "gpt2-one_lag": "Previous-word Tenure only",
    "gpt2-excess": "Tenure in excess of two steps",
    "gpt2-visits": "Node visits only",
    "gpt2-tenure_visits": "Tenure + node visits",
}


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a5b0b7")
    ax.grid(axis="x", color="#e6edf2", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.axvline(0, color="#9eacb6", lw=1)


def draw_pairs(archive, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), dpi=165, sharey=True)
    baseline = archive["gpt2-controls"][0]
    ids = archive["gpt2-controls"][1]
    palette = (("#7e9dbc", "#245580"), ("#c5927c", "#954f37"))
    data = []
    for i, family in enumerate(("gpt2", "lstm")):
        before, after = [
            delta(archive[f"{family}-{tag}"][0], baseline, ids)
            for tag in ("surprisal", "tenure")
        ]
        data.append(
            (
                before,
                after,
                delta(
                    archive[f"{family}-tenure"][0],
                    archive[f"{family}-surprisal"][0],
                    ids,
                ),
            )
        )
    low = min(0, min(v - se for model in data for v, se in model[:2]) - 130)
    high = max(v + se for model in data for v, se in model[:2]) + 230
    for ax, label, colors, observations in zip(axes, ("GPT-2", "LSTM"), palette, data):
        style(ax)
        ax.set_title(label, loc="left", weight="semibold", fontsize=14)
        for i, ((score, se), color) in enumerate(zip(observations[:2], colors)):
            ax.errorbar(score, i, xerr=se, fmt="o", ms=8, color=color, lw=2, capsize=3)
            ax.annotate(
                f"+{score:,.0f}",
                (score + se, i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=11,
                color="#273a48",
            )
        estimate, se = observations[2]
        ax.text(
            0.03,
            0.08,
            f"Tenure increment  +{estimate:,.0f} ± {se:,.0f} SE",
            transform=ax.transAxes,
            fontsize=10.5,
            color="#344654",
        )
        ax.set_yticks([0, 1], ["Surprisal only", "Surprisal + Tenure"])
        ax.set_ylim(1.9, -0.55)
        ax.set_xlim(low, high)
        ax.set_xlabel("LOO ELPD gain over controls only")
    fig.suptitle(
        "Does Tenure improve the reading-time model?",
        x=0.19,
        y=0.96,
        ha="left",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.19,
        0.09,
        "Each fold holds out one reading time. Bars show one paired SE, clustered by reader.",
        fontsize=10.5,
        color="#455664",
    )
    fig.subplots_adjust(left=0.19, right=0.98, top=0.78, bottom=0.23, wspace=0.19)
    fig.savefig(folder / "loo-surprisal.png", facecolor="white")
    plt.close(fig)


def draw_extensions(archive, folder):
    base = archive["gpt2-tenure"][0]
    ids = archive["gpt2-tenure"][1]
    names = (
        "gpt2-tenure",
        "gpt2-one_lag",
        "gpt2-excess",
        "gpt2-visits",
        "gpt2-tenure_visits",
    )
    labels = (
        "Tenure (reference)",
        "Previous-word Tenure only",
        "Tenure above two steps",
        "Node visits only",
        "Tenure + node visits",
    )
    values = [delta(archive[name][0], base, ids) for name in names]
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=165)
    style(ax)
    colors = ("#4d5c67", "#29587d", "#29587d", "#8c4f33", "#8c4f33")
    for i, ((v, se), color) in enumerate(zip(values, colors)):
        ax.errorbar(v, i, xerr=se, fmt="o", ms=7, color=color, lw=2, capsize=3)
        ax.annotate(
            f"{v:+,.0f} ± {se:,.0f}" if i else "",
            (v + se, i),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=11,
        )
    ax.set_yticks(range(len(names)), labels)
    ax.set_ylim(len(names) - 0.45, -0.55)
    ax.set_xlim(
        min(v - se for v, se in values) - 100, max(v + se for v, se in values) + 200
    )
    ax.set_xlabel("Change in LOO ELPD relative to GPT-2 + Tenure")
    fig.suptitle(
        "Comparing parser predictors with GPT-2",
        x=0.28,
        y=0.94,
        ha="left",
        fontsize=18.5,
        weight="bold",
    )
    fig.text(
        0.28,
        0.087,
        "The points show paired differences. Bars show one SE, clustered by reader.",
        fontsize=10.5,
        color="#455664",
    )
    fig.subplots_adjust(left=0.28, right=0.95, top=0.82, bottom=0.23)
    fig.savefig(folder / "loo-extensions.png", facecolor="white")
    plt.close(fig)


def draw_effects(archive, folder):
    fig, ax = plt.subplots(figsize=(9.7, 4.5), dpi=165)
    style(ax)
    terms = ("Tenure_S", "tenure_p1_s", "tenure_p2_s")
    labels = ("Current word", "Previous word", "Two words back")
    for i, (name, label, color) in enumerate(
        (
            ("gpt2-tenure", "GPT-2 + Tenure", "#245580"),
            ("lstm-tenure", "LSTM + Tenure", "#954f37"),
        )
    ):
        entries = archive[name][2]["coefficients"]
        means = np.array([entries[k]["mean"] for k in terms])
        low = np.array([entries[k]["q025"] for k in terms])
        high = np.array([entries[k]["q975"] for k in terms])
        ax.errorbar(
            means,
            np.arange(3) + (i - 0.5) * 0.21,
            xerr=[means - low, high - means],
            fmt="o" if i == 0 else "s",
            color=color,
            ms=7,
            capsize=3,
            lw=1.7,
            label=label,
        )
    ax.set_yticks(range(3), labels)
    ax.set_ylim(2.6, -0.75)
    ax.set_xlabel("Change in reading time per SD of Tenure (ms)")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    fig.suptitle(
        "Tenure at the current word and two lags",
        x=0.21,
        y=0.94,
        ha="left",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.21,
        0.105,
        "Posterior means and 95% credible intervals from the full-data Bayesian fits.",
        fontsize=10.5,
        color="#455664",
    )
    fig.subplots_adjust(left=0.21, right=0.96, top=0.80, bottom=0.24)
    fig.savefig(folder / "bayesian-tenure-effects.png", facecolor="white")
    plt.close(fig)


def summarize(results, output, images):
    images.mkdir(parents=True, exist_ok=True)
    archive = {name: read_loo(results, name) for name in MODELS}
    ids = archive["gpt2-controls"][1]
    baseline = archive["gpt2-controls"][0]
    assert all(np.array_equal(group, ids) for _, group, _, _ in archive.values())
    with (output / "loo-comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "elpd_loo",
                "gain_vs_controls",
                "paired_se_vs_controls",
                "exact_refits",
                "max_reported_rhat",
            ]
        )
        for name, label in MODELS.items():
            score, group, report, refits = archive[name]
            writer.writerow(
                [
                    label,
                    float(score.sum()),
                    *delta(score, baseline, group),
                    refits,
                    max(item["rhat_max"] for item in report["diagnostics"].values()),
                ]
            )
    with (output / "loo-contrasts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "reference", "delta_elpd", "reader_clustered_se"])
        for a, b in (
            ("gpt2-tenure", "gpt2-surprisal"),
            ("lstm-tenure", "lstm-surprisal"),
            *(
                (v, "gpt2-tenure")
                for v in (
                    "gpt2-one_lag",
                    "gpt2-excess",
                    "gpt2-visits",
                    "gpt2-tenure_visits",
                )
            ),
        ):
            writer.writerow(
                [MODELS[a], MODELS[b], *delta(archive[a][0], archive[b][0], ids)]
            )
    draw_pairs(archive, images)
    draw_extensions(archive, images)
    draw_effects(archive, images)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("results", type=Path)
    cli.add_argument("images", type=Path)
    args = cli.parse_args()
    summarize(args.results, args.results, args.images)
