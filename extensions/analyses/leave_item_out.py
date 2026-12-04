"""Evaluate each reading time after leaving its whole item pair out of training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
import torch

from bayesian.fit import GaussianBlocks, build_design, run_posterior
from bayesian.loo_scores import delta
from quivers.diagnostics.convergence import rhat

from .run import CONFIG, ModelSpec, read_models


def pointwise_score(x, z, readers, y, jacobian, samples):
    beta = samples["beta"].flatten(0, 1)
    person = samples["by_person"].flatten(0, 1).reshape(len(beta), -1, z.shape[1])
    sigma = samples["sigma"].flatten(0, 1)
    item_sd = samples["item_sd"].flatten(0, 1)
    # The test item's Gaussian intercept has its prior distribution in this fold.
    scale = (sigma.square() + item_sd.square()).sqrt()
    output = []
    for start in range(0, len(x), 400):
        batch = slice(start, start + 400)
        mean = x[batch] @ beta.T + torch.einsum(
            "ik,dik->id", z[batch], person[:, readers[batch], :]
        )
        scores = -0.5 * ((y[batch, None] - mean) / scale).square()
        scores -= scale.log() + 0.5 * math.log(2 * math.pi)
        output.append(scores.logsumexp(1) - math.log(len(beta)) + jacobian[batch])
    return torch.cat(output).numpy()


def fold(path, spec, omitted, draws, warmup):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    x, z, item, reader, y, log_jacobian, _ = build_design(
        path, spec.family, spec.base, **spec.columns()
    )
    test = item == omitted
    keep = ~test
    if not torch.equal(torch.unique(reader[keep]), torch.unique(reader)):
        raise ValueError(
            "Item-pair CV expects every reader to have training observations."
        )
    _, train_item = torch.unique(item[keep], return_inverse=True)
    blocks = GaussianBlocks(x[keep], z[keep], train_item, reader[keep], y[keep])

    def sample(chains, draws, warmup):
        samples = run_posterior(
            blocks, chains=chains, warmup=warmup, draws=draws, seed=740 + omitted
        ).samples
        diagnostics = {
            "rhat": {
                site: float(rhat(samples[site]).max())
                for site in ("beta", "sigma", "item_sd", "slope_sd")
            },
            "chains": chains,
            "draws_per_chain": draws,
            "warmup": warmup,
        }
        return samples, diagnostics

    samples, diagnostics = sample(2, draws, warmup)
    if max(diagnostics["rhat"].values()) > 1.025:
        samples, diagnostics = sample(4, max(1250, draws), max(500, warmup))
    score = pointwise_score(
        x[test], z[test], reader[test], y[test], log_jacobian[test], samples
    )
    return omitted, test.numpy(), score, diagnostics


def run_fold(arguments):
    return fold(*arguments)


def evaluate(path, spec, draws, warmup, workers):
    _, _, items, readers, y, _, _ = build_design(
        path, spec.family, spec.base, **spec.columns()
    )
    arguments = [(path, spec, int(item), draws, warmup) for item in items.unique()]
    elpd = np.empty(len(y))
    diagnostics = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item, mask, score, rhat_by_site in pool.map(run_fold, arguments):
            elpd[mask] = score
            diagnostics[str(item)] = rhat_by_site
            print(spec.label, item + 1, round(float(score.sum()), 2), flush=True)
    return elpd, items.numpy(), readers.numpy(), diagnostics


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("designs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("model")
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--draws", type=int, default=500)
    cli.add_argument("--warmup", type=int, default=350)
    args = cli.parse_args()
    if version("quivers") != "0.75.0":
        cli.error("Install quivers==0.75.0.")
    torch.set_num_threads(1)
    spec = read_models(args.config)[args.model]
    source = args.designs / f"{spec.family}-design.npz"
    reference_name = f"{spec.family}-tenure"
    reference = ModelSpec(
        spec.family, "tenure", [], reference_name, "Parser-step Tenure"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "comparison.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "reference", "delta_elpd", "item_pair_se"])
        ref, ref_items, ref_readers, diagnostics = evaluate(
            source, reference, args.draws, args.warmup, args.workers
        )
        np.savez_compressed(
            args.output / f"{reference_name}.npz", elpd=ref, item=ref_items
        )
        report = {reference_name: diagnostics}
        score, items, readers, diagnostics = evaluate(
            source, spec, args.draws, args.warmup, args.workers
        )
        if not np.array_equal(items, ref_items) or not np.array_equal(
            readers, ref_readers
        ):
            raise ValueError("Item CV needs aligned responses.")
        np.savez_compressed(args.output / f"{args.model}.npz", elpd=score, item=items)
        report[args.model] = diagnostics
        writer.writerow([args.model, reference_name, *delta(score, ref, items)])
        (args.output / "diagnostics.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
