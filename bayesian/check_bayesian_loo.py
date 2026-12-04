"""Check the block-Gaussian LOO scores against a dense Gaussian oracle."""

import math
from pathlib import Path

import torch
from quivers.modeling import Model
from bayesian.fit import GaussianBlocks, model_data
from bayesian.reloo import predictive_score


def check():
    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(74)
    n = 13
    x = torch.column_stack((torch.ones(n), torch.randn(n, 2, generator=gen)))
    z = torch.column_stack((torch.ones(n), torch.randn(n, generator=gen)))
    item = torch.arange(n) % 3
    participant = torch.arange(n) % 4
    y = torch.randn(n, generator=gen)
    block = GaussianBlocks(x, z, item, participant, y)
    sigma, item_sd, slope_sd = 0.8, 0.3, torch.tensor([0.5, 0.24])
    z_group = torch.nn.functional.one_hot(participant).unsqueeze(-1) * z.unsqueeze(1)
    item_group = torch.nn.functional.one_hot(item).to(x.dtype)
    cov = (
        sigma**2 * torch.eye(n)
        + 0.25 * x @ x.T
        + item_sd**2 * item_group @ item_group.T
    )
    random = (z_group * slope_sd).flatten(1)
    cov += random @ random.T
    precision = torch.linalg.inv(cov)
    d = precision.diagonal()
    oracle = 0.5 * (d.log() - math.log(2 * math.pi) - (precision @ y).square() / d)
    actual = block.integrated_log_prob(torch.arange(n), sigma, item_sd, slope_sd)
    torch.testing.assert_close(actual, oracle)
    for i in range(n):
        take = torch.arange(n) != i
        training = GaussianBlocks(
            x[take], z[take], item[take], participant[take], y[take]
        )
        held = predictive_score(
            training,
            x[i],
            z[i],
            item[i],
            participant[i],
            y[i],
            sigma,
            item_sd,
            slope_sd,
        )
        torch.testing.assert_close(held, oracle[i])

    bound = Model(Path(__file__).with_name("mixed_reading_time.qvr").read_text()).bind(
        model_data(block)
    )
    beta = torch.randn(3, generator=gen)
    by_item = torch.randn(3, generator=gen)
    by_person = torch.randn(4, 2, generator=gen)
    replay = {
        "beta": beta,
        "by_item": by_item,
        "by_person": by_person.flatten(),
        "sigma": torch.tensor([[sigma]]),
        "item_sd": torch.tensor([[item_sd]]),
        "slope_sd": slope_sd,
    }
    trace = bound.trace(replay)
    expected = x @ beta + (z * by_person[participant]).sum(-1) + by_item[item]
    torch.testing.assert_close(trace.sites["mu"].value, expected)
    print("QVR predictor and both Gaussian LOO calculations match their oracles.")


if __name__ == "__main__":
    check()
