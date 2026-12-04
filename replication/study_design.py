"""Fixed and varying effects for the published mixed models."""

import numpy as np
import torch


TENURE = ("Tenure_S", "tenure_p1_s", "tenure_p2_s")
SURPRISAL = ("surprisal_s", "surprisal_s_p1", "surprisal_s_p2")


def tensors(table, family, model_name, center=None, scale=None):
    outcome = torch.as_tensor(table["RT"].copy())
    rt_center = outcome.mean() if center is None else center
    rt_scale = outcome.std() if scale is None else scale
    one = torch.ones_like(outcome)
    fixed = [("Intercept", one), ("WordPosition_s", table["WordPosition_s"])]
    for lag in ("", "_p1", "_p2"):
        frequency = f"logfreq_s{lag}"
        length = f"length_s{lag}"
        fixed.extend(
            [
                (frequency, table[frequency]),
                (length, table[length]),
                (f"{frequency}:{length}", table[frequency] * table[length]),
            ]
        )
    slopes = []
    if model_name != "baseline":
        fixed.extend((name, table[name]) for name in SURPRISAL)
        slopes.extend(SURPRISAL[:2])
    if model_name == "tenure":
        if family == "lstm":
            slopes = slopes[:1]
        fixed.extend((name, table[name]) for name in TENURE)
        slopes.extend(TENURE[:2])

    def matrix(columns):
        return torch.stack(
            [
                torch.as_tensor(value.copy()) if not torch.is_tensor(value) else value
                for value in columns
            ],
            dim=1,
        )

    participant = torch.as_tensor(table["participant"].copy().astype(np.int64)) - 1
    item = torch.as_tensor(table["item"].copy().astype(np.int64)) - 1
    values = {
        "x": matrix([column for _, column in fixed]),
        "z": matrix([one, *(table[name] for name in slopes)]),
        "participant": participant,
        "item": item,
        "rt": (outcome - rt_center) / rt_scale,
    }
    sizes = {
        "Row": outcome.numel(),
        "Coefficient": len(fixed),
        "Participant": int(participant.max()) + 1,
        "Item": int(item.max()) + 1,
        "Slope": len(slopes) + 1,
    }
    return values, sizes, [name for name, _ in fixed], float(rt_center), float(rt_scale)
