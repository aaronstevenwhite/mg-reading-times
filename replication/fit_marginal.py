"""Maximum-likelihood and REML fits of the Gaussian QVR reading-time model."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t
import torch
from replication.study_design import tensors
from replication.marginal_kernels import MarginalGaussian


def statistics(values, sizes):
    """Pack the rowwise cross-products used by the QVR likelihood."""
    x, z, y = values["x"], values["z"], values["rt"]
    group = values["participant"]
    items = torch.nn.functional.one_hot(values["item"], sizes["Item"]).to(x.dtype)
    q = torch.column_stack((items, x, y))
    zz = torch.zeros(sizes["Participant"], z.shape[1], z.shape[1], dtype=x.dtype)
    zq = torch.zeros(sizes["Participant"], z.shape[1], q.shape[1], dtype=x.dtype)
    zz.index_add_(0, group, z[:, :, None] * z[:, None, :])
    zq.index_add_(0, group, z[:, :, None] * q[:, None, :])
    return zz, zq, q.T @ q


def summarize_coefficients(likelihood, point, terms, center, scale, reml):
    parameter = torch.tensor(point, requires_grad=True)
    loss = likelihood(parameter, reml)
    beta, variance = likelihood.coefficients()
    result = {}
    df = None
    if reml:
        (gradient,) = torch.autograd.grad(
            loss, parameter, create_graph=True, retain_graph=True
        )
        hessian = torch.stack(
            [
                torch.autograd.grad(value, parameter, retain_graph=True)[0]
                for value in gradient
            ]
        )
        covariance = torch.linalg.pinv(hessian.detach(), hermitian=True)
        jacobian = torch.stack(
            [
                torch.autograd.grad(value, parameter, retain_graph=True)[0]
                for value in variance
            ]
        )
        variance_of_var = ((jacobian @ covariance) * jacobian).sum(dim=1)
        df = (2 * variance.square() / variance_of_var).detach().numpy()

    for index, term in enumerate(terms):
        estimate = float(beta[index].detach()) * scale
        if index == 0:
            estimate += center
        se = float(variance[index].detach().sqrt()) * scale
        statistic = estimate / se
        entry = dict(estimate_ms=estimate, se_ms=se, statistic=statistic)
        if df is not None and np.isfinite(df[index]) and df[index] > 0:
            entry["satterthwaite_df"] = float(df[index])
            entry["p"] = float(2 * student_t.sf(abs(statistic), df[index]))
        result[term] = entry
    return result


def fit(input_file, family, variant, output):
    if version("quivers") != "0.75.0":
        raise RuntimeError("Install quivers==0.75.0.")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    with np.load(input_file) as data:
        table = dict(zip(data["names"], data["values"].T, strict=True))
    values, sizes, terms, center, scale = tensors(table, family, variant)
    n = sizes["Row"]
    stats = statistics(values, sizes)
    likelihood = MarginalGaussian(stats, sizes)
    slopes = sizes["Slope"]
    start = np.log([0.85, 0.06, 0.45, *([0.06] * (slopes - 1))])
    summary = {}
    for reml in (False, True):

        def objective(theta):
            parameter = torch.tensor(theta, requires_grad=True)
            value = likelihood(parameter, reml)
            value.backward()
            return float(value.detach()), parameter.grad.numpy().copy()

        initial, _ = objective(start)
        print(family, variant, "REML" if reml else "ML", "initial", initial, flush=True)
        optimum = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-12.0, 3.0)] * len(start),
            options={"maxiter": 200, "ftol": 1e-13, "gtol": 2e-5},
        )
        effective_n = n - int(reml) * len(terms)
        log_likelihood = -float(optimum.fun) - effective_n * np.log(scale)
        total_parameters = len(terms) + len(start)
        best_gradient = (objective(optimum.x)[1]).tolist()
        summary["reml" if reml else "ml"] = {
            "status": str(optimum.message),
            "converged": bool(optimum.success),
            "iterations": int(optimum.nit),
            "log_likelihood": log_likelihood,
            "aic": -2 * log_likelihood + 2 * total_parameters,
            "bic": -2 * log_likelihood + np.log(n) * total_parameters,
            "scale_ms": (scale * np.exp(optimum.x)).tolist(),
            "initial_deviance": 2 * initial,
            "gradient": best_gradient,
            "fixed_effects": summarize_coefficients(
                likelihood, optimum.x, terms, center, scale, reml
            ),
        }
        start = optimum.x
        print(
            family,
            variant,
            "REML" if reml else "ML",
            "AIC",
            summary["reml" if reml else "ml"]["aic"],
            flush=True,
        )
    output.write_text(
        json.dumps(
            {
                "quivers": version("quivers"),
                "family": family,
                "model": variant,
                "n": n,
                "sizes": sizes,
                "fits": summary,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("family", choices=("gpt2", "lstm"))
    parser.add_argument("model", choices=("baseline", "surprisal", "tenure"))
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    fit(args.input_npz, args.family, args.model, args.output_json)
