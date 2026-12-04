"""Run the QVR parser and turn its returned proof terms into tensor input."""

import argparse
import csv
import json
from pathlib import Path

import torch
from quivers.dsl import load, load_deduction

HERE = Path(__file__).parent
TENURE_SOURCE = HERE / "tenure.qvr"


def atoms(name):
    return ("atom", name)


def tokenize(sentence):
    return [word.casefold().rstrip(",!?") for word in sentence.rstrip(".").split()]


def leaf_order(proof, address=""):
    constructor, *children = proof
    if constructor == "word":
        return [((children[0], 4), address)]
    if constructor == "silent":
        return [(tuple(children), address)]
    if constructor not in {"unary", "branch"}:
        raise ValueError(f"Unknown proof constructor {constructor}")
    return [
        leaf
        for index, child in enumerate(children, start=1)
        for leaf in leaf_order(child, address + str(index))
    ]


def word_tenure(tenure, proof):
    leaves = sorted(leaf_order(proof))
    addresses = [address for _, address in leaves]
    nodes = sorted(
        {address[:i] for address in addresses for i in range(len(address) + 1)}
    )
    index = {node: i for i, node in enumerate(nodes)}
    result = tenure.run(
        "word_tenure",
        [index[node[:-1]] for node in nodes],
        [len(node) for node in nodes],
        [[leaf.startswith(node) for leaf in addresses] for node in nodes],
        [index[leaf] for leaf in addresses],
        len(leaves),
        static_arguments=(f"N={len(nodes)}", f"L={len(leaves)}"),
    )
    values = [int(value) for value in result.value]
    pronounced = sorted(
        (position, value, leaf)
        for ((position, slot), leaf), value in zip(leaves, values, strict=True)
        if slot == 4
    )
    if [position for position, _, _ in pronounced] != list(range(len(pronounced))):
        raise ValueError("The proof must pronounce each token exactly once.")
    return pronounced


def grammar(path=HERE / "mg_parser.qvr"):
    return load_deduction(path, "MG"), load(TENURE_SOURCE)


def positioned_axioms(words):
    end = len(words)
    positions = [("at", i, i + 1, ("word", i)) for i in range(end)]
    slots = [
        ("slots", i, i, *(("silent", i, k) for k in range(4))) for i in range(end + 1)
    ]
    boundaries = [("boundary", i, ("coordinate", i)) for i in range(end + 1)]
    query = ("query_span", 0, end)
    yes = torch.tensor(1.0)
    return [(fact, yes) for fact in [*positions, *slots, *boundaries, query]]


def run_chart(mg, words):
    return mg.run(words, extra_axioms=positioned_axioms(words))


def candidates(mg, words):
    return [
        proof
        for (_, _, _, proof), weight in run_chart(mg, words).goal_items
        if bool(weight)
    ]


def format_term(term):
    if isinstance(term, tuple):
        head, *arguments = term
        return f"{head}({', '.join(map(format_term, arguments))})"
    return str(term)


def stimuli(inputs):
    with (inputs / "items_RelativeClause.gpt2.csv.scaled").open() as data:
        by_key = {}
        for row in csv.DictReader(data):
            by_key[int(row["item"]), row["condition"]] = row["Sentence"]
    return by_key


def parse_stimuli(inputs, output):
    torch.set_num_threads(1)
    mg, tenure = grammar()
    report = []
    for (item, condition), sentence in sorted(stimuli(inputs).items()):
        words = tokenize(sentence)
        proofs = candidates(mg, words)
        if len(proofs) != 1:
            print(f"{item} {condition}: {len(proofs)} parses: {sentence}", flush=True)
            for proof in proofs[:5]:
                print(proof, flush=True)
        if len(proofs) == 1:
            values = word_tenure(tenure, proofs[0])
            scores = [value for _, value, _ in values]
            addresses = [address for _, _, address in values]
        else:
            scores = addresses = []
        report.append(
            {
                "item": item,
                "condition": condition,
                "sentence": sentence,
                "words": words,
                "proofs": len(proofs),
                "tenure": scores,
                "addresses": addresses,
            }
        )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Parsed {sum(row['proofs'] == 1 for row in report)}/{len(report)}", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_directory", type=Path, nargs="?")
    parser.add_argument("output_json", type=Path, nargs="?")
    parser.add_argument("--sentence")
    parser.add_argument(
        "--chart", action="store_true", help="print the QVR query's items and weights"
    )
    args = parser.parse_args()
    if args.chart and args.sentence is None:
        parser.error("--chart requires --sentence")
    if args.sentence:
        if args.input_directory or args.output_json:
            parser.error("--sentence takes no positional arguments")
        torch.set_num_threads(1)
        mg, meter = grammar()
        words = tokenize(args.sentence)
        if args.chart:
            answers = run_chart(mg, words).goal_items
            for item, weight in answers:
                print(f"{format_term(item)}  {'true' if bool(weight) else 'false'}")
            if not answers:
                print("[]")
            raise SystemExit(0)
        result = [
            dict(
                proof=proof,
                words=[
                    {"word": words[i], "tenure": tenure, "base_address": address}
                    for i, tenure, address in word_tenure(meter, proof)
                ],
            )
            for proof in candidates(mg, words)
        ]
        print(json.dumps(result, indent=2))
    elif args.input_directory and args.output_json:
        parse_stimuli(args.input_directory, args.output_json)
    else:
        parser.error("give input_directory and output_json, or --sentence")
