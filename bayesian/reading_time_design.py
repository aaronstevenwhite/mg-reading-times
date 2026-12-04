"""Join the release tables and assemble QVR inputs for the behavioral models."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from quivers.dsl import load

HERE = Path(__file__).parent
COLUMNS = ("surprisal_s", "logfreq_s", "length_s")
INPUTS = ("sum_surprisal_s", "logfreq_s", "length_s")
MAX_ITEM = 38


def read_csv(path):
    with path.open() as file:
        yield from csv.DictReader(file)


def standardize(module, values):
    return (
        module.run(
            "standardize",
            torch.tensor(values, dtype=torch.float64),
            float(len(values)),
            static_arguments=(f"N={len(values)}",),
        )
        .value.detach()
        .numpy()
    )


def prepare(
    inputs, parsed, output, released_tenure=False, metrics=("visits", "excess")
):
    torch.set_num_threads(1)
    module = load(HERE / "preprocess.qvr")
    proofs = json.loads(parsed.read_text())
    assert all(row["proofs"] == 1 for row in proofs), "Each sentence needs one proof."
    # Tenure is scaled over the full stimulus set, as in the published analysis.
    keys = [
        (row["item"], row["condition"], pos)
        for row in proofs
        for pos in range(1, len(row["tenure"]) + 1)
    ]
    scores = standardize(module, [t for row in proofs for t in row["tenure"]])
    parsed_tenure = dict(zip(keys, scores, strict=True))
    # Preserve the release's observation mask. Values come from the parser.
    published = {
        (int(row["Item"]), row["Type"], int(row["WordPosition"])): float(row["Tenure"])
        for row in read_csv(inputs / "MGTenure.csv")
        if row["Tenure"]
    }
    if released_tenure:
        tenure = dict(
            zip(published, standardize(module, list(published.values())), strict=True)
        )
    else:
        tenure = {
            key: score for key, score in parsed_tenure.items() if key in published
        }

    extensions = {}
    for metric in metrics:
        if all(metric in row for row in proofs):
            raw = [value for row in proofs for value in row[metric]]
            extensions[metric] = dict(zip(keys, standardize(module, raw), strict=True))
        elif any(metric in row for row in proofs):
            raise ValueError(f"Incomplete word predictions for {metric}.")

    read_times = []
    for row in read_csv(inputs / "RelativeClauseSet.csv"):
        item = int(row["item"])
        if item > MAX_ITEM:
            continue
        sentence = row["Sentence"].replace("%2C", ",")
        try:
            rt = float(row["RT"])
        except ValueError:
            rt = np.nan
        if rt < 0 or rt > 7000:
            rt = np.nan
        read_times.append(
            (item, row["MD5"], sentence, int(row["WordPosition"]), row["Type"], rt)
        )
    read_times.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    participants = {
        participant: i
        for i, participant in enumerate(sorted({row[1] for row in read_times}), 1)
    }
    keep_keys = []
    output.mkdir(parents=True, exist_ok=True)
    for family in ("gpt2", "lstm"):
        source = inputs / f"items_RelativeClause.{family}.csv.scaled"
        lexical = {}
        for row in read_csv(source):
            if int(row["item"]) > MAX_ITEM:
                continue
            key = row["Sentence"], int(row["word_pos"]) + 1
            if key in lexical:
                raise ValueError(f"Repeated lexical predictor row: {key}")
            lexical[key] = [
                float(row[name]) if row[name] else np.nan for name in INPUTS
            ]

        rows = []
        keys = []
        history = []
        previous = None
        for item, participant, sentence, position, cond, rt in read_times:
            trial = item, participant
            if trial != previous:
                history = []
                previous = trial
            tenure_key = (item, cond, position)
            current = [
                *lexical.get((sentence, position), [np.nan] * 3),
                tenure.get(tenure_key, np.nan),
                *(values.get(tenure_key, np.nan) for values in extensions.values()),
            ]
            history = [current, *history[:3]]
            if len(history) < 4 or position == len(sentence.split(" ")):
                continue
            h = np.asarray(history)
            if not (
                np.isfinite(rt)
                and np.isfinite(h[:, :2]).all()
                and np.isfinite(h[:3, 3]).all()
                and np.isfinite(h[:3, 2]).all()
            ):
                continue
            rows.append(
                [
                    position,
                    item - 24,
                    participants[participant],
                    rt,
                    h[0, 3],
                    *h[:, 0],
                    *h[:, 1],
                    *h[:, 2],
                    *h[1:3, 3],
                    *h[:3, 4:].T.reshape(-1),
                ]
            )
            keys.append((item, participant, sentence, position, cond))
        if keep_keys:
            assert keys == keep_keys, "Models need the same response rows."
        keep_keys = keys
        names = ["WordPosition", "item", "participant", "RT", "Tenure_S"]
        for name in COLUMNS:
            names += [name, *(f"{name}_p{i}" for i in (1, 2, 3))]
        names += ["tenure_p1_s", "tenure_p2_s"]
        for name in extensions:
            names += [f"{name.title()}_S", f"{name}_p1_s", f"{name}_p2_s"]
        names.append("WordPosition_s")
        rows = np.asarray(rows)
        rows = np.column_stack([rows, standardize(module, rows[:, 0])])
        np.savez_compressed(output / f"{family}-design.npz", values=rows, names=names)
        print(
            family,
            len(rows),
            "rows,",
            len(np.unique(rows[:, 2])),
            "participants",
            flush=True,
        )
