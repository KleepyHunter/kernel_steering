import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def install(chars):
    original = chars.solve_log_sinkhorn

    def solve(cost, source, target):
        try:
            return original(cost, source, target)
        except RuntimeError as e:
            if "did not converge" not in str(e):
                raise
        c = cost.double().cpu().numpy()
        a = source.double().cpu().numpy()
        b = target.double().cpu().numpy()
        a = a / a.sum()
        b = b / b.sum()
        reg = chars.CHARS_SINKHORN_REGULARIZATION
        v = np.zeros(len(b))
        count = 0
        for eps in np.geomspace(max(reg, float(c.max())), reg, num=14):

            def dual(v):
                z = (v[None, :] - c) / eps
                return eps * a.dot(logsumexp(z, axis=1)) - v.dot(b), (
                    a @ softmax(z, axis=1) - b
                )

            opt = minimize(
                dual,
                v,
                method="L-BFGS-B",
                jac=True,
                options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 2000, "maxls": 80},
            )
            v = opt.x - opt.x[0]
            count += opt.nit
        pi = torch.tensor(
            a[:, None] * softmax((v[None, :] - c) / reg, axis=1), dtype=torch.float32
        )
        err = max(
            (pi.sum(0) - target.cpu()).abs().max().item(),
            (pi.sum(1) - source.cpu()).abs().max().item(),
        )
        assert err <= chars.CHARS_SINKHORN_TOLERANCE, (err, c.max())
        return pi, count, err

    chars.solve_log_sinkhorn = solve
