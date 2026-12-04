"""Blocked Gaussian Gibbs updates and pointwise PSIS-LOO for the QVR model."""

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import log_ndtr, ndtri_exp
import torch
from quivers.diagnostics.convergence import ess, rhat
from quivers.diagnostics.elpd import psis_weights
from quivers.inference.mcmc import GibbsKernel, MCMC
from quivers.modeling import Model

SITES = ("beta", "by_item", "by_person", "sigma", "item_sd", "slope_sd")
SOURCE = Path(__file__).with_name("mixed_reading_time.qvr")
LND = math.log(2 * math.pi)
AFFINE = (400.0, 250.0)


def build_design(
    path, family, variant, *, extra_fixed=(), extra_slopes=(), surprisal_slopes=None
):
    with np.load(path) as raw:
        data = dict(zip(raw["names"], raw["values"].T, strict=True))
    x_terms = [
        ("Intercept", np.ones(len(data["RT"]))),
        ("WordPosition_s", data["WordPosition_s"]),
    ]
    for lag in ("", "_p1", "_p2"):
        freq, length = f"logfreq_s{lag}", f"length_s{lag}"
        x_terms += [
            (freq, data[freq]),
            (length, data[length]),
            (f"{freq}:{length}", data[freq] * data[length]),
        ]
    surprise = ["surprisal_s", "surprisal_s_p1", "surprisal_s_p2"]
    z_terms = [] if variant == "controls" else surprise[:2]
    if variant != "controls":
        x_terms.extend((term, data[term]) for term in surprise)
    added = {
        "tenure": ["Tenure_S", "tenure_p1_s", "tenure_p2_s"],
        "one_lag": ["tenure_p1_s"],
        "visits": ["Visits_S", "visits_p1_s", "visits_p2_s"],
        "excess": ["Excess_S", "excess_p1_s", "excess_p2_s"],
        "tenure_visits": [
            "Tenure_S",
            "tenure_p1_s",
            "tenure_p2_s",
            "Visits_S",
            "visits_p1_s",
            "visits_p2_s",
        ],
    }.get(variant, [])
    if surprisal_slopes is not None:
        if variant == "controls" or len(set(surprisal_slopes)) != len(surprisal_slopes):
            raise ValueError("Surprisal slopes require distinct available lag slots.")
        if not set(surprisal_slopes) <= {0, 1, 2}:
            raise ValueError("Surprisal slope indices must be 0, 1, or 2.")
        z_terms = [surprise[lag] for lag in surprisal_slopes]
    elif variant == "tenure" and family == "lstm":
        z_terms = z_terms[:1]  # The released +Tenure LSTM specification.
    # The joint extension adds node visits to the fixed effects while
    # retaining the participant slopes of the GPT-2 + Tenure reference.
    z_terms += added[:2]
    fixed_terms = [*added, *extra_fixed]
    if len(set(fixed_terms)) != len(fixed_terms):
        raise ValueError("Each added fixed effect must appear once.")
    if len(set(extra_slopes)) != len(extra_slopes) or not set(extra_slopes) <= set(
        extra_fixed
    ):
        raise ValueError("Additional slopes must be unique and have a fixed effect.")
    z_terms.extend(extra_slopes)
    x_terms.extend((term, data[term]) for term in fixed_terms)
    x = torch.as_tensor(np.column_stack([array for _, array in x_terms]))
    z = torch.as_tensor(
        np.column_stack([np.ones(len(x)), *(data[term] for term in z_terms)])
    )
    item = torch.as_tensor(data["item"].astype(np.int64)) - 1
    participant = torch.as_tensor(data["participant"].astype(np.int64)) - 1
    y = torch.as_tensor((data["RT"] - AFFINE[0]) / AFFINE[1])
    log_jacobian = torch.full_like(y, -math.log(AFFINE[1]))
    return x, z, item, participant, y, log_jacobian, [name for name, _ in x_terms]


def slice_scale(previous, ss, n, prior, generator):
    """One invariant slice transition for the Gaussian scale's full conditional."""

    def log_density(u):
        return (1 - n) * u - 0.5 * (ss * math.exp(-2 * u) + math.exp(2 * u) / prior**2)

    def uniform():
        return float(torch.rand((), generator=generator))

    location = math.log(previous)
    ceiling = log_density(location) + math.log(max(uniform(), 1e-15))
    width = 2.0 / math.sqrt(n)
    left = location - width * uniform()
    right = left + width
    while log_density(left) > ceiling:
        left -= width
    while log_density(right) > ceiling:
        right += width
    while True:
        trial = left + (right - left) * uniform()
        if log_density(trial) >= ceiling:
            return math.exp(trial)
        if trial < location:
            left = trial
        else:
            right = trial


class GaussianBlocks:
    """Joint normal coefficient draw via the crossed model's Schur complement."""

    def __init__(self, x, z, item, person, y):
        self.x, self.z, self.item, self.person, self.y = x, z, item, person, y
        self.groups, self.slopes = int(person.max()) + 1, z.shape[1]
        self.k, self.items = x.shape[1], int(item.max()) + 1
        self.q = torch.column_stack(
            (x, torch.nn.functional.one_hot(item, self.items))
        ).to(y.dtype)
        all_q = torch.column_stack((self.q, y))
        self.qq = all_q.T @ all_q
        self.zz = z.new_zeros(self.groups, self.slopes, self.slopes)
        self.zq = z.new_zeros(self.groups, self.slopes, all_q.shape[1])
        self.zz.index_add_(0, person, z[:, :, None] * z[:, None, :])
        self.zq.index_add_(0, person, z[:, :, None] * all_q[:, None, :])

    def factors(self, sigma, item_sd, slope_sd):
        invvar = sigma**-2
        la = torch.linalg.cholesky(invvar * self.zz + torch.diag(slope_sd**-2))
        white = torch.linalg.solve_triangular(la, invvar * self.zq, upper=False)
        w = white.flatten(0, 1)
        effective = invvar * self.qq - w.T @ w
        p = torch.cat(
            (
                self.y.new_full((self.k,), 4.0),
                self.y.new_full((self.items,), item_sd**-2),
            )
        )
        lh = torch.linalg.cholesky(effective[:-1, :-1] + torch.diag(p))
        white_rhs = torch.linalg.solve_triangular(lh, effective[:-1, -1:], upper=False)
        return la, white, lh, white_rhs

    def update(self, generator, current, latent):
        sigma = float(current["sigma"].reshape(()))
        item_sd = float(current["item_sd"].reshape(()))
        slopes = current["slope_sd"].reshape(-1)
        la, white, lh, white_rhs = self.factors(sigma, item_sd, slopes)
        coef = torch.linalg.solve_triangular(
            lh.T,
            white_rhs
            + torch.randn(white_rhs.shape, generator=generator, dtype=lh.dtype),
            upper=True,
        ).flatten()
        u_white = white[:, :, -1:] - (white[:, :, :-1] @ coef[:, None])
        u = torch.linalg.solve_triangular(
            la.mT,
            u_white + torch.randn(u_white.shape, generator=generator, dtype=la.dtype),
            upper=True,
        ).squeeze(-1)
        q_y = torch.cat((coef, self.y.new_tensor([-1])))
        rss = (
            q_y @ self.qq @ q_y
            + 2 * (u * (self.zq @ q_y)).sum()
            + ((self.zz @ u.unsqueeze(-1)).squeeze(-1) * u).sum()
        )
        sigma = slice_scale(sigma, float(rss), len(self.y), 1.0, generator)
        item_sd = slice_scale(
            item_sd, float(coef[self.k :].square().sum()), self.items, 0.5, generator
        )
        updated_slopes = [
            slice_scale(float(old), float(ss), self.groups, 0.5, generator)
            for old, ss in zip(slopes, u.square().sum(dim=0), strict=True)
        ]
        # Interweave with the noncentered parameterization. Conditional on
        # standard-normal effects each slope SD has a truncated-normal law.
        for j in range(self.slopes):
            unit = u[:, j] / updated_slopes[j]
            zzj = self.zz[:, j, j]
            others = (
                -self.zq[:, j, :] @ q_y - (self.zz[:, j, :] * u).sum(-1) + zzj * u[:, j]
            )
            precision = float((unit.square() * zzj).sum()) / sigma**2 + 4
            mean = float((unit * others).sum()) / (sigma**2 * precision)
            sd = 1 / math.sqrt(precision)
            log_u = math.log(max(float(torch.rand((), generator=generator)), 1e-15))
            updated_slopes[j] = mean - sd * float(
                ndtri_exp(log_ndtr(mean / sd) + log_u)
            )
            u[:, j] = unit * updated_slopes[j]
        return {
            "beta": coef[: self.k].reshape_as(current["beta"]),
            "by_item": coef[self.k :].reshape_as(current["by_item"]),
            "by_person": u.reshape_as(current["by_person"]),
            "sigma": self.y.new_tensor(sigma).reshape_as(current["sigma"]),
            "item_sd": self.y.new_tensor(item_sd).reshape_as(current["item_sd"]),
            "slope_sd": self.y.new_tensor(updated_slopes).reshape_as(
                current["slope_sd"]
            ),
        }

    def integrated_log_prob(self, picks, sigma, item_sd, slope_sd):
        """log p(y_i | y_-i, scales) after integrating the Gaussian coefficients."""
        la, white, lh, white_rhs = self.factors(sigma, item_sd, slope_sd)
        qmean = torch.linalg.solve_triangular(lh.T, white_rhs, upper=True)
        groups = self.person[picks]
        u_white = white[groups, :, -1:] - white[groups, :, :-1] @ qmean
        u_mean = torch.linalg.solve_triangular(
            la[groups].mT, u_white, upper=True
        ).squeeze(-1)
        z = self.z[picks]
        mu = (self.q[picks] @ qmean).squeeze(-1) + (u_mean * z).sum(-1)
        whitened_z = torch.linalg.solve_triangular(
            la[groups], z[:, :, None], upper=False
        )
        adj = self.q[picks] - (white[groups, :, :-1].mT @ whitened_z).squeeze(-1)
        glob = torch.linalg.solve_triangular(lh, adj.T, upper=False)
        latent_var = whitened_z.square().sum((1, 2)) + glob.square().sum(0)
        precision = sigma**-2 - latent_var * sigma**-4
        return 0.5 * (
            precision.log()
            - LND
            - (self.y[picks] - mu).square() / (sigma**4 * precision)
        )


def model_data(blocks):
    return {
        "x": blocks.x,
        "z": blocks.z,
        "item": blocks.item,
        "person_slope": blocks.person[:, None] * blocks.slopes
        + torch.arange(blocks.slopes)[None, :],
        "slope_of": torch.arange(blocks.slopes).repeat(blocks.groups),
        "rt": blocks.y,
    }


def run_posterior(blocks, *, chains, warmup, draws, seed):
    bound = Model(SOURCE.read_text()).bind(model_data(blocks))
    initials = {
        "beta": blocks.y.new_zeros(blocks.k),
        "by_item": blocks.y.new_zeros(blocks.items),
        "by_person": blocks.y.new_zeros(blocks.groups * blocks.slopes),
        "sigma": 1.0,
        "item_sd": 0.15,
        "slope_sd": blocks.y.new_full((blocks.slopes,), 0.25),
    }
    sampler = MCMC(
        GibbsKernel(SITES, update=blocks.update),
        num_warmup=warmup,
        num_samples=draws,
        num_chains=chains,
        seed=seed,
        initial_values=initials,
    )
    return sampler.run(bound.require_tensor_program(), bound.input, bound.tensor_data())


def psis(scores, efficiency):
    result = psis_weights(scores, r_eff=efficiency)
    return (
        (scores + result.log_weights).flatten(0, 1).logsumexp(0),
        result.pareto_k,
        result.good_k,
    )


def loo(blocks, result, jac):
    draws = result.samples
    chains, n_draw = draws["sigma"].shape[:2]
    total = chains * n_draw
    beta = draws["beta"].reshape(total, blocks.k)
    by_item = draws["by_item"].reshape(total, blocks.items)
    by_person = draws["by_person"].reshape(total, blocks.groups, blocks.slopes)
    sd = draws["sigma"].reshape(total, 1)
    efficiency = max(
        0.05, min(1.0, float(ess(draws["sigma"], method="mean").min()) / total)
    )
    points = []
    kh = []
    threshold = None
    for pick in torch.arange(len(blocks.y)).split(512):
        mu = beta @ blocks.x[pick].T + by_item[:, blocks.item[pick]]
        for slope in range(blocks.slopes):
            mu += by_person[:, blocks.person[pick], slope] * blocks.z[pick, slope]
        raw = -0.5 * (LND + ((blocks.y[pick] - mu) / sd).square()) - sd.log()
        score, k, threshold = psis(raw.reshape(chains, n_draw, -1), efficiency)
        points.append(score + jac[pick])
        kh.append(k)
    points = torch.cat(points)
    kh = torch.cat(kh)
    flagged = torch.where((kh > threshold) | torch.isinf(kh))[0]
    print("PSIS", len(flagged), "of", len(kh), "trigger integrated scoring", flush=True)
    repaired = kh.clone()
    if len(flagged):
        item_sds = draws["item_sd"].reshape(total)
        slope_sds = draws["slope_sd"].reshape(total, blocks.slopes)
        integrated = torch.stack(
            [
                blocks.integrated_log_prob(
                    flagged, float(sigma), float(item_sd), slopes
                )
                for sigma, item_sd, slopes in zip(
                    sd.flatten(), item_sds, slope_sds, strict=True
                )
            ]
        )
        score, k, _ = psis(integrated.reshape(chains, n_draw, -1), efficiency)
        points[flagged] = score + jac[flagged]
        repaired[flagged] = k
    return points, kh, repaired, threshold


def fit(
    path,
    family,
    variant,
    output,
    chains,
    warmup,
    draws,
    seed,
    score=True,
    *,
    extra_fixed=(),
    extra_slopes=(),
    surprisal_slopes=None,
):
    if version("quivers") != "0.75.0":
        raise RuntimeError("Install quivers==0.75.0.")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    started = perf_counter()
    x, z, item, person, rt, jac, terms = build_design(
        path,
        family,
        variant,
        extra_fixed=extra_fixed,
        extra_slopes=extra_slopes,
        surprisal_slopes=surprisal_slopes,
    )
    blocks = GaussianBlocks(x, z, item, person, rt)
    print(
        "SAMPLING",
        family,
        variant,
        len(rt),
        blocks.groups,
        chains,
        warmup,
        draws,
        flush=True,
    )
    result = run_posterior(blocks, chains=chains, warmup=warmup, draws=draws, seed=seed)
    print(
        "DRAWS",
        result.num_draws,
        "after",
        round(perf_counter() - started, 2),
        "seconds",
        flush=True,
    )
    parameters = {}
    samples = result.samples
    for name in ("beta", "sigma", "item_sd", "slope_sd"):
        chain = samples[name]
        parameters[name] = {
            "rhat_max": float(rhat(chain).max()) if chains > 1 else None,
            "ess_min": float(ess(chain, method="bulk").min()),
        }
    betas = samples["beta"].reshape(-1, len(terms)) * AFFINE[1]
    betas[:, 0] += AFFINE[0]
    coefficients = {
        term: dict(
            mean=float(v.mean()),
            q025=float(v.quantile(0.025)),
            q975=float(v.quantile(0.975)),
        )
        for term, v in zip(terms, betas.T, strict=True)
    }
    report = {
        "quivers": version("quivers"),
        "family": family,
        "variant": variant,
        "n": len(rt),
        "chains": chains,
        "warmup": warmup,
        "draws_per_chain": draws,
        "seed": seed,
        "sampler": "blocked Gibbs with slice updates for scales",
        "diagnostics": parameters,
        "coefficients": coefficients,
    }
    if extra_fixed:
        report.update(extra_fixed=list(extra_fixed), extra_slopes=list(extra_slopes))
    if surprisal_slopes is not None:
        report["surprisal_slopes"] = list(surprisal_slopes)
    if score:
        points, raw_k, k, threshold = loo(blocks, result, jac)
        np.savez_compressed(
            output.with_suffix(".npz"),
            elpd=points.numpy(),
            raw_k=raw_k.numpy(),
            k=k.numpy(),
            participant=person.numpy(),
        )
        report.update(
            elpd=float(points.sum()),
            good_k=threshold,
            conditional_pareto_k_above_threshold=int((raw_k > threshold).sum()),
            final_pareto_k_above_threshold=int((k > threshold).sum()),
        )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "DONE",
        family,
        variant,
        report.get("elpd"),
        round(perf_counter() - started, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("family", choices=("gpt2", "lstm"))
    p.add_argument(
        "variant",
        choices=(
            "controls",
            "surprisal",
            "tenure",
            "one_lag",
            "visits",
            "excess",
            "tenure_visits",
        ),
    )
    p.add_argument("output", type=Path)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--draws", type=int, default=750)
    p.add_argument("--seed", type=int, default=74)
    p.add_argument("--sample-only", action="store_true")
    a = p.parse_args()
    fit(
        a.input,
        a.family,
        a.variant,
        a.output,
        a.chains,
        a.warmup,
        a.draws,
        a.seed,
        not a.sample_only,
    )
