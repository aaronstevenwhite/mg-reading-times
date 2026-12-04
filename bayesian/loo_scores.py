"""Read pointwise LOO scores and summarize paired score differences."""

import json

import numpy as np


def read_loo(folder, name):
    report = json.loads((folder / f"{name}.json").read_text())
    with np.load(folder / f"{name}.npz") as archive:
        elpd = archive["elpd"].copy()
        ids = archive["participant"].copy()
        flagged = np.flatnonzero(archive["k"] > report["good_k"])
    for index in flagged:
        exact = json.loads((folder / "reloo" / f"{name}-{index}.json").read_text())
        assert exact["index"] == index
        elpd[index] = exact["elpd"]
    return elpd, ids, report, len(flagged)


def delta(a, b, participant):
    paired = a - b
    grouped = np.bincount(participant, weights=paired)
    return float(paired.sum()), float(np.sqrt(len(grouped) * grouped.var(ddof=1)))
