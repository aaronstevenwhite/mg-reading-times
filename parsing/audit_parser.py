"""Compare string-derived predictions with the released derivations and Tenure table."""

import argparse
import csv
import json
from pathlib import Path
import re

from parsing.parse_stimuli import candidates, grammar, tokenize, word_tenure
from parsing.validate_tenure import qvr_tenure


SILENT = re.compile(r"(?:C|T|v|D)[0-9]*")


def audit(inputs, parsed, output):
    predictions = json.loads(parsed.read_text())
    mg, meter = grammar()
    unknown = (
        "the bus driver who the kids followed wondered about the location of a hotel"
    )
    unseen = "the chef who the kids hired wondered about the location of a hotel"
    invalid = "the bus driver who the kids followed the kids wondered about the location of a hotel"
    assert len(candidates(mg, tokenize(unseen))) == 1
    assert not candidates(mg, tokenize(invalid))
    parsed_example = candidates(mg, tokenize(unknown))
    assert len(parsed_example) == 1
    assert word_tenure(meter, parsed_example[0])[6][1] == 8
    assert (
        word_tenure(
            meter,
            candidates(
                mg,
                tokenize(
                    "the bus driver who followed the kids wondered about the location of a hotel"
                ),
            )[0],
        )[4][1]
        == 1
    )

    with (inputs / "MGTenure.csv").open() as source:
        published = {
            (int(row["Item"]), row["Type"], int(row["WordPosition"])): int(
                row["Tenure"]
            )
            for row in csv.DictReader(source)
        }
    compared, same, address_same, different_length = 0, 0, 0, []
    mismatches, csv_mismatches = [], []
    for result in predictions:
        item, condition = result["item"], result["condition"]
        prefix = "src" if condition == "RC_Subj" else "orc"
        source = inputs / "derivations" / f"{prefix}_{item}.linear"
        rows = [
            tuple(value.strip() for value in line.split(";"))
            for line in source.read_text().splitlines()
            if line.strip()
        ]
        gold = [
            (address, value)
            for (word, address), value in zip(
                rows, qvr_tenure(meter, rows), strict=True
            )
            if not SILENT.fullmatch(word)
        ]
        if len(gold) != len(result["tenure"]):
            different_length.append([item, condition, len(gold), len(result["tenure"])])
        else:
            for i, ((gold_address, gold_tenure), actual, address) in enumerate(
                zip(gold, result["tenure"], result["addresses"], strict=True), 1
            ):
                compared += 1
                same += actual == gold_tenure
                address_same += gold_address == address
                if actual != gold_tenure:
                    mismatches.append([item, condition, i, gold_tenure, actual])
        if item <= 38:
            for i, actual in enumerate(result["tenure"], 1):
                original = published.get((item, condition, i))
                if actual != original:
                    csv_mismatches.append([item, condition, i, original, actual])
    report = {
        "parsed": sum(result["proofs"] == 1 for result in predictions),
        "gold_comparable_pronounced_leaves": compared,
        "gold_matching_word_tenure": same,
        "gold_matching_word_addresses": address_same,
        "gold_word_tenure_disagreements": mismatches,
        "gold_stimulus_length_disagreements": different_length,
        "analysis_csv_disagreements": csv_mismatches,
        "unseen_sentence_parsed": unseen,
        "invalid_sentence_rejected": invalid,
    }
    print(json.dumps(report, indent=2))
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("parsed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.inputs, args.parsed, args.output)
