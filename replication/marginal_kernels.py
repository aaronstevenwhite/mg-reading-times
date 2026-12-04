"""Tensor-executable QVR blocks for the profiled Gaussian likelihood."""

from pathlib import Path

import torch
from quivers.modeling import Model

HERE = Path(__file__).parent
FACTOR = (HERE / "random_effect_factor.qvr").read_text()
UPDATE = (HERE / "schur_update.qvr").read_text()
LOSS = (HERE / "marginal_loss.qvr").read_text()
VARIANCE = (HERE / "fixed_variance.qvr").read_text()


def forward_source(width):
    arguments = []
    lines = []
    outputs = []
    for row in range(width):
        arguments.extend(
            (f"rhs{row} : Real[Fin Batch, Fin Col]", f"logmul{row} : Real")
        )
        for col in range(row + 1):
            arguments.append(f"l{row}_{col} : Real[Fin Batch, Fin Col]")
        earlier = " - ".join(f"l{row}_{col} * w{col}" for col in range(row))
        subtract = f" - {earlier}" if earlier else ""
        lines.append(
            f"    let w{row} = (exp(logmul{row}) * rhs{row}{subtract}) / l{row}_{row}"
        )
        outputs.append(f"w{row}")
    result = outputs[0] if width == 1 else f"({', '.join(outputs)})"
    return "\n".join(
        [
            "object Batch : FinSet _",
            "object Col : FinSet _",
            "object Out : Real 1",
            "",
            f"export program forward_solve({', '.join(arguments)}) : Batch -> Out",
            *lines,
            f"    return {result}",
            "",
        ]
    )


class Kernel:
    def __init__(self, source):
        self.model = Model(source)
        self.bound = None

    def __call__(self, **data):
        if self.bound is None:
            self.bound = self.model.bind(data)
        bound = self.bound
        return bound.require_tensor_program().rsample(bound.input, observations=data)


class MarginalGaussian:
    def __init__(self, stats, sizes):
        self.zz, self.zq, self.qq = stats
        self.person = Kernel(FACTOR)
        self.item = Kernel(FACTOR)
        self.fixed = Kernel(FACTOR)
        self.person_solve = Kernel(forward_source(sizes["Slope"]))
        self.item_solve = Kernel(forward_source(sizes["Item"]))
        self.fixed_solve = Kernel(forward_source(sizes["Coefficient"]))
        self.person_update = Kernel(UPDATE)
        self.item_update = Kernel(UPDATE)
        self.profile = Kernel(LOSS)
        self.beta_solve = Kernel(forward_source(sizes["Coefficient"]))
        self.inverse_solve = Kernel(forward_source(sizes["Coefficient"]))
        self.beta_variance = Kernel(VARIANCE)
        self.n_item = sizes["Item"]
        self.n_coef = sizes["Coefficient"]
        self.n = self.qq.new_tensor(float(sizes["Row"]))
        self.df = self.qq.new_tensor(float(self.n_coef))
        self.zero = self.qq.new_tensor(0.0)
        self.person_eye = self.eye(self.zz)
        self.item_eye = self.eye(self.qq[None, : self.n_item, : self.n_item])

    @staticmethod
    def eye(gram):
        return torch.eye(gram.size(-1), dtype=gram.dtype).expand_as(gram)

    @staticmethod
    def factor(kernel, gram, shift, logsd, logscale):
        return kernel(
            gram=gram,
            shift=shift,
            log_scale=logscale,
            left=logsd[None, :, None].expand_as(gram),
            right=logsd[None, None, :].expand_as(gram),
        ).reshape_as(gram)

    @staticmethod
    def solve(kernel, lower, rhs, multiplier):
        width = lower.shape[-1]
        data = {}
        for row in range(width):
            data[f"rhs{row}"] = rhs[:, row, :]
            data[f"logmul{row}"] = multiplier[row]
            for col in range(row + 1):
                data[f"l{row}_{col}"] = lower[:, row, col, None].expand_as(
                    data[f"rhs{row}"]
                )
        solved = kernel(**data)
        if width == 1:
            return solved.reshape_as(rhs)
        return torch.stack(
            [solved[f"w{i}"].reshape_as(data[f"rhs{i}"]) for i in range(width)], dim=1
        )

    @staticmethod
    def reduce(kernel, gram, delta, log_scale):
        flat = delta.reshape(-1, delta.shape[-1])
        return kernel(
            gram=gram, left=flat.T, right=flat, log_scale=log_scale
        ).reshape_as(gram)

    def __call__(self, parameter, reml):
        logsigma, logitem, logsubject = parameter[0], parameter[1], parameter[2:]
        inverse_variance = -2 * logsigma
        person_lower = self.factor(
            self.person, self.zz, self.person_eye, logsubject, inverse_variance
        )
        person_delta = self.solve(
            self.person_solve, person_lower, self.zq, logsubject + inverse_variance
        )
        person_adjusted = self.reduce(
            self.person_update, self.qq, person_delta, inverse_variance
        )

        j = self.n_item
        item_gram = person_adjusted[None, :j, :j]
        item_lower = self.factor(
            self.item, item_gram, self.item_eye, logitem.expand(j), self.zero
        )
        item_delta = self.solve(
            self.item_solve,
            item_lower,
            person_adjusted[None, :j, j:],
            logitem.expand(j),
        )
        adjusted = self.reduce(
            self.item_update, person_adjusted[j:, j:], item_delta, self.zero
        )

        fixed_gram = adjusted[None, :-1, :-1]
        fixed_lower = self.factor(
            self.fixed,
            fixed_gram,
            torch.zeros_like(fixed_gram),
            self.zero.expand(self.n_coef),
            self.zero,
        )
        whitened = self.solve(
            self.fixed_solve,
            fixed_lower,
            adjusted[None, :-1, -1:],
            self.zero.expand(self.n_coef),
        )
        self.fixed_lower = fixed_lower
        self.whitened = whitened
        return self.profile(
            person_factor=person_lower.diagonal(dim1=-2, dim2=-1).reshape(-1),
            item_factor=item_lower.diagonal(dim1=-2, dim2=-1).reshape(-1),
            fixed_factor=fixed_lower.diagonal(dim1=-2, dim2=-1).reshape(-1),
            whitened=whitened.reshape(-1),
            yy=adjusted[-1, -1],
            n=self.n,
            df=self.df,
            log_residual=logsigma,
            reml=self.qq.new_tensor(float(reml)),
        ).reshape(())

    def coefficients(self):
        lower = self.fixed_lower
        reverse_factor = lower.transpose(-1, -2).flip(dims=(-2, -1))
        beta = (
            self.solve(
                self.beta_solve,
                reverse_factor,
                self.whitened.flip(dims=(1,)),
                self.zero.expand(self.n_coef),
            )
            .flip(dims=(1,))
            .reshape(-1)
        )
        inverse = self.solve(
            self.inverse_solve, lower, self.eye(lower), self.zero.expand(self.n_coef)
        ).squeeze(0)
        variance = self.beta_variance(inverse_factor_columns=inverse.T)
        return beta, variance.reshape(-1)
