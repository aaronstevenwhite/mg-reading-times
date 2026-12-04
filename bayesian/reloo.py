"""Refit the flagged PSIS-LOO units, leaving out exactly one reading time."""

import argparse
import json
import math
from pathlib import Path

import torch

from bayesian.fit import GaussianBlocks, LND, build_design, run_posterior


def predictive_score(blocks, x, z, item, person, y, sigma, item_sd, slope_sd):
    la, white, lh, white_rhs = blocks.factors(sigma, item_sd, slope_sd)
    q = torch.cat((x, torch.nn.functional.one_hot(item, blocks.items)))
    mean_q = torch.linalg.solve_triangular(lh.T, white_rhs, upper=True)
    mean_u_white = white[person, :, -1:] - white[person, :, :-1] @ mean_q
    mean_u = torch.linalg.solve_triangular(
        la[person].T, mean_u_white, upper=True
    ).flatten()
    mu = q @ mean_q.flatten() + z @ mean_u
    z_white = torch.linalg.solve_triangular(la[person], z[:, None], upper=False)
    adj = q[:, None] - white[person, :, :-1].T @ z_white
    q_white = torch.linalg.solve_triangular(lh, adj, upper=False)
    variance = sigma**2 + z_white.square().sum() + q_white.square().sum()
    return -0.5 * (LND + variance.log() + (y - mu).square() / variance)


def refit(
    path,
    family,
    variant,
    index,
    output,
    *,
    extra_fixed=(),
    extra_slopes=(),
    surprisal_slopes=None,
):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    x, z, item, person, y, jac, _ = build_design(
        path,
        family,
        variant,
        extra_fixed=extra_fixed,
        extra_slopes=extra_slopes,
        surprisal_slopes=surprisal_slopes,
    )
    mask = torch.arange(len(y)) != index
    blocks = GaussianBlocks(x[mask], z[mask], item[mask], person[mask], y[mask])
    samples = run_posterior(
        blocks, chains=2, warmup=300, draws=700, seed=135 + index
    ).samples
    sigmas = samples["sigma"].reshape(-1)
    item_sds = samples["item_sd"].reshape(-1)
    slope_sds = samples["slope_sd"].reshape(len(sigmas), blocks.slopes)
    logds = torch.stack(
        [
            predictive_score(
                blocks,
                x[index],
                z[index],
                item[index],
                person[index],
                y[index],
                float(s),
                float(j),
                d,
            )
            for s, j, d in zip(sigmas, item_sds, slope_sds, strict=True)
        ]
    )
    score = float(logds.logsumexp(0) - math.log(len(logds)) + jac[index])
    case = dict(family=family, variant=variant, index=index, elpd=score)
    output.write_text(json.dumps(case) + "\n")
    print(case, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("family")
    cli.add_argument("variant")
    cli.add_argument("index", type=int)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    refit(args.data, args.family, args.variant, args.index, args.output)
