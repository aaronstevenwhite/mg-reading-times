"""Run the gold-derivation traversal in Quivers 0.75 and compare it with mgproc."""

import argparse
import csv
import json
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
import re
import sys

import torch
from quivers.dsl import load


SILENT = re.compile(r"(?:C|T|v|D)[0-9]*")
CONDITIONS = {"src": "RC_Subj", "orc": "RC_Obj"}


def read_surface_order(path):
    leaves = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        word, address = (part.strip() for part in line.split(";", maxsplit=1))
        if not address.isdigit():
            raise ValueError(f"Invalid Gorn address {address!r} in {path}")
        leaves.append((word, address))
    return leaves


def qvr_tenure(program, leaves):
    addresses = [address for _, address in leaves]
    nodes = sorted({a[:i] for a in addresses for i in range(len(a) + 1)})
    node_id = {node: i for i, node in enumerate(nodes)}
    result = program.run(
        "word_tenure",
        [node_id[node[:-1]] for node in nodes],
        [len(node) for node in nodes],
        [[leaf.startswith(node) for leaf in addresses] for node in nodes],
        [node_id[leaf] for leaf in addresses],
        len(leaves),
        static_arguments=(f"N={len(nodes)}", f"L={len(leaves)}"),
    )
    return [int(value) for value in result.value]


def analyze(inputs, mgproc, output):
    sys.path.insert(0, str(mgproc))
    from mgproc import tree_from_file

    if version("quivers") not in {"0.75.0", "0.88.0"}:
        raise RuntimeError("Install Quivers 0.75.0 or 0.88.0 for this reproduction.")
    torch.set_num_threads(1)
    model = load(Path(__file__).with_name("tenure.qvr"))

    with (inputs / "MGTenure.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        paper_rows = list(reader)
    grouped = defaultdict(list)
    for row in paper_rows:
        grouped[int(row["Item"]), row["Type"]].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: int(row["WordPosition"]))

    mismatches = []
    changed_for_fit = []
    different_lengths = []
    aligned_words = equal_tenure = checked_leaves = 0
    for order in sorted((inputs / "derivations").glob("*.linear")):
        condition, number = order.stem.split("_")
        item = int(number)
        condition = CONDITIONS[condition]
        leaves = read_surface_order(order)
        observed = qvr_tenure(model, leaves)
        external = tree_from_file(str(order.with_suffix("")))
        expected = [external.struct[address].tenure() for _, address in leaves]
        if observed != expected:
            raise AssertionError(f"QVR and mgproc differ for {order.stem}")
        checked_leaves += len(leaves)

        pronounced = [
            (word, value)
            for (word, _), value in zip(leaves, observed, strict=True)
            if not SILENT.fullmatch(word)
        ]
        destination = grouped[item, condition]
        if len(pronounced) != len(destination):
            different_lengths.append(
                {
                    "item": item,
                    "condition": condition,
                    "derivation": len(pronounced),
                    "spreadsheet": len(destination),
                }
            )
            continue
        for (word, actual), row in zip(pronounced, destination, strict=True):
            aligned_words += 1
            published = int(row["Tenure"])
            if actual == published:
                equal_tenure += 1
                continue
            discrepancy = {
                "item": item,
                "condition": condition,
                "position": int(row["WordPosition"]),
                "derivation_word": word,
                "published_word": row["EachWord"],
                "qvr": actual,
                "released_csv": published,
            }
            mismatches.append(discrepancy)
            if item < 39:
                row["Tenure"] = str(actual)
                changed_for_fit.append(discrepancy)

    with (output / "TenureForRefit.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(paper_rows)
    report = {
        "quivers": version("quivers"),
        "derivations": len(list((inputs / "derivations").glob("*.linear"))),
        "leaves_matched_to_mgproc": checked_leaves,
        "equal_csv_values": equal_tenure,
        "compared_csv_values": aligned_words,
        "different_lengths": different_lengths,
        "different_tenure": mismatches,
        "changed_values_for_refit": changed_for_fit,
    }
    (output / "tenure-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("mgproc", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    analyze(options.inputs, options.mgproc, options.output)
