"""Fit one model specification and individually refit its flagged LOO folds."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tomllib

import numpy as np

from bayesian.fit import fit
from bayesian.reloo import refit

CONFIG = Path(__file__).with_name("models.toml")


def column(predictor, lag):
    if lag == 0:
        return f"{predictor.title()}_S"
    if lag in (1, 2):
        return f"{predictor}_p{lag}_s"
    raise ValueError(f"Unsupported lag {lag}. Use 0, 1, or 2.")


@dataclass(frozen=True)
class ModelSpec:
    family: str
    base: str
    terms: list[str]
    reference: str
    label: str
    slopes: dict[str, list[int]] | None = None
    surprisal_slopes: list[int] | None = None
    warmup: int = 500
    draws: int = 750

    def columns(self):
        return {
            "extra_fixed": tuple(
                column(term, lag) for term in self.terms for lag in range(3)
            ),
            "surprisal_slopes": self.surprisal_slopes,
            "extra_slopes": tuple(
                column(term, lag)
                for term, lags in (self.slopes or {}).items()
                for lag in lags
            ),
        }


def read_models(path):
    with path.open("rb") as handle:
        return {
            name: ModelSpec(**spec)
            for name, spec in tomllib.load(handle)["models"].items()
        }


def run(designs, output, name, spec, *, chains, warmup, draws, seed):
    design = designs / f"{spec.family}-design.npz"
    model = output / f"{name}.json"
    fits = output / "reloo"
    fits.mkdir(parents=True, exist_ok=True)
    fit(
        design,
        spec.family,
        spec.base,
        model,
        chains,
        spec.warmup if warmup is None else warmup,
        spec.draws if draws is None else draws,
        seed,
        **spec.columns(),
    )
    report = json.loads(model.read_text())
    with np.load(model.with_suffix(".npz")) as archive:
        flagged = np.flatnonzero(archive["k"] > report["good_k"])
    for index in flagged:
        refit(
            design,
            spec.family,
            spec.base,
            int(index),
            fits / f"{name}-{index}.json",
            **spec.columns(),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("designs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("models", nargs="*")
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--chains", type=int, default=4)
    cli.add_argument("--warmup", type=int)
    cli.add_argument("--draws", type=int)
    cli.add_argument("--seed", type=int, default=74)
    args = cli.parse_args()
    all_models = read_models(args.config)
    selected = args.models or list(all_models)
    unknown = set(selected) - all_models.keys()
    if unknown:
        cli.error(f"Unknown model names {', '.join(sorted(unknown))}")
    for name in selected:
        run(
            args.designs,
            args.output,
            name,
            all_models[name],
            chains=args.chains,
            warmup=args.warmup,
            draws=args.draws,
            seed=args.seed,
        )
