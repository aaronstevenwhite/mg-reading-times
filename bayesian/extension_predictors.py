"""Compute two alternative word-level predictors on the same QVR proofs."""

import argparse
import json
from pathlib import Path

import torch

from parsing.parse_stimuli import candidates, grammar, leaf_order, tokenize


def measures(module, proof):
    leaves = sorted(leaf_order(proof))
    addresses = [address for _, address in leaves]
    nodes = sorted({a[:i] for a in addresses for i in range(len(a) + 1)})
    index = {node: i for i, node in enumerate(nodes)}
    parents = [index[node[:-1]] for node in nodes]
    depth = [len(node) for node in nodes]
    dominates = [[leaf.startswith(node) for leaf in addresses] for node in nodes]
    leaf_ids = [index[leaf] for leaf in addresses]
    positions = [i for i, ((_, slot), _) in enumerate(leaves) if slot == 4]
    words = [leaf_ids[pos] for pos in positions]
    indices = (f"N={len(nodes)}", f"L={len(leaves)}")
    all_tenure = module.run(
        "word_tenure",
        parents,
        depth,
        dominates,
        leaf_ids,
        len(leaves),
        static_arguments=indices,
    ).value
    tenure = [int(all_tenure[i]) for i in positions]
    visits = module.run(
        "visits_between_words",
        depth,
        dominates,
        words,
        [words[0], *words[:-1]],
        len(leaves),
        static_arguments=(*indices, f"W={len(words)}"),
    ).value
    excess = module.run(
        "nontrivial_tenure", tenure, static_arguments=(f"W={len(words)}",)
    ).value
    return tenure, [int(v) for v in visits], [int(v) for v in excess]


def generate(parsed_path, output):
    torch.set_num_threads(1)
    mg, metrics = grammar()
    parsed = json.loads(parsed_path.read_text())
    for row in parsed:
        proofs = candidates(mg, tokenize(row["sentence"]))
        assert len(proofs) == 1
        tenure, visits, excess = measures(metrics, proofs[0])
        assert tenure == row["tenure"]
        row.update(visits=visits, excess=excess)
    output.write_text(json.dumps(parsed, indent=2) + "\n")
    print("Alternative metrics validated on", len(parsed), "proof terms")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parsed", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    generate(args.parsed, args.output)
