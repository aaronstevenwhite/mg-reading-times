"""Evaluate memory predictors on the proof returned for each stimulus."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
from quivers.dsl import load
import torch

from parsing.parse_stimuli import (
    candidates,
    grammar,
    leaf_order,
    stimuli,
    tokenize,
    word_tenure,
)
from bayesian.reading_time_design import prepare

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
METRICS = ("queue", "word_clock", "referent_clock")
# These noun lexemes modify the next noun in the released stimuli.
COMPOUND_MODIFIERS = {"bus", "movie", "table"}


def referent_lexemes(grammar_path):
    """Find nominal heads and finite lexical verbs in the study lexicon."""
    lexicon = grammar_path.read_text().split("    lexicon\n", 1)[1]
    entries = re.findall(r'^\s*"([^"]+)"\s*:\s*(.+)\s+=\s+word\s*$', lexicon, re.M)
    introducers = {
        word
        for word, features in entries
        if any(
            category in features
            for category in (
                "NounFeatures",
                "Cat(NameLast,",
                "Cat(Possessor,",
                "Cat(PredMain,",
                "Cat(PredRel,",
            )
        )
    }
    # The lone bare nominal adjunct uses a DP entry in this grammar.
    introducers.add("accounting")
    return introducers - COMPOUND_MODIFIERS


def metrics_on_proof(proof, visit_module, metric_module, weights):
    leaves = sorted(leaf_order(proof))
    addresses = [address for _, address in leaves]
    nodes = sorted(
        {address[:i] for address in addresses for i in range(len(address) + 1)}
    )
    ids = {node: i for i, node in enumerate(nodes)}
    parents = [ids[node[:-1]] for node in nodes]
    word_nodes = [ids[node] for (_, slot), node in leaves if slot == 4]
    word_positions = [pos for (pos, slot), _ in leaves if slot == 4]
    if word_positions != list(range(len(weights))):
        raise ValueError("The proof must pronounce each word exactly once.")
    visits = [
        int(value)
        for value in visit_module.run(
            "visit_order",
            [len(node) for node in nodes],
            [[leaf.startswith(node) for leaf in addresses] for node in nodes],
            len(leaves),
            static_arguments=(f"N={len(nodes)}", f"L={len(leaves)}"),
        ).value
    ]
    predicted = [visits[parent] for parent in parents]
    predicted[ids[""]] = 1
    scan = [visits[node] for node in word_nodes]
    began = [predicted[node] for node in word_nodes]
    word_axis = (f"W={len(scan)}",)

    def count_events(weight):
        return [
            int(value)
            for value in metric_module.run(
                "intervening_events",
                began,
                scan,
                weight,
                static_arguments=word_axis,
            ).value
        ]

    queue = [
        int(value)
        for value in metric_module.run(
            "pending_at_scan",
            predicted,
            visits,
            scan,
            static_arguments=(f"N={len(nodes)}", *word_axis),
        ).value
    ]
    return {
        "tenure": [end - begin for begin, end in zip(began, scan, strict=True)],
        "addresses": [nodes[node] for node in word_nodes],
        "queue": queue,
        "word_clock": count_events([1] * len(scan)),
        "referent_clock": count_events(weights),
        "referent_weights": weights,
    }


def measure(inputs, grammar_path, annotations=None):
    torch.set_num_threads(1)
    chart, visit_module = grammar(grammar_path)
    metric_module = load(HERE / "memory.qvr")
    if annotations is None:
        lexemes = referent_lexemes(grammar_path)
    else:
        weight_rows = {
            (row["item"], row["condition"]): (row["words"], row["referent_weights"])
            for row in annotations
        }
        if len(weight_rows) != len(annotations):
            raise ValueError("Referent annotations repeat an item and condition.")
    rows = []
    for (item, condition), sentence in sorted(stimuli(inputs).items()):
        words = tokenize(sentence)
        proofs = candidates(chart, words)
        if len(proofs) != 1:
            raise ValueError(
                f"{item} {condition} needs exactly one proof, got {len(proofs)}."
            )
        if annotations is None:
            weights = [int(word in lexemes) for word in words]
        else:
            annotated_words, weights = weight_rows[item, condition]
            if annotated_words != words or len(weights) != len(words):
                raise ValueError(
                    f"{item} {condition} has misaligned referent annotations."
                )
            if any(type(value) is not int or value < 0 for value in weights):
                raise ValueError(f"{item} {condition} has an invalid referent weight.")
        measures = metrics_on_proof(proofs[0], visit_module, metric_module, weights)
        expected = [value for _, value, _ in word_tenure(visit_module, proofs[0])]
        if measures["tenure"] != expected:
            raise ValueError(f"{item} {condition} changed the original Tenure.")
        rows.append(
            dict(
                item=item,
                condition=condition,
                sentence=sentence,
                words=words,
                proofs=1,
                **measures,
            )
        )
    return rows


def save_item_pairs(output):
    """Save the paired item index used to aggregate cross-validation uncertainty."""
    groups = []
    for family in ("gpt2", "lstm"):
        with np.load(output / f"{family}-design.npz") as design:
            item = list(design["names"]).index("item")
            groups.append(design["values"][:, item].astype(np.int64) - 1)
    if not np.array_equal(*groups):
        raise ValueError("Surprisal families must use the same item-pair rows.")
    np.savez_compressed(output / "item-pairs.npz", item_pair=groups[0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--grammar", type=Path, default=ROOT / "parsing" / "mg_parser.qvr")
    cli.add_argument(
        "--referents",
        type=Path,
        help="Reuse referent annotations from a predictor JSON.",
    )
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    annotations = json.loads(args.referents.read_text()) if args.referents else None
    rows = measure(args.inputs, args.grammar, annotations)
    predictions = args.output / "predictors.json"
    predictions.write_text(json.dumps(rows, indent=2) + "\n")
    prepare(args.inputs, predictions, args.output, metrics=METRICS)
    save_item_pairs(args.output)
