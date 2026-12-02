"""Gradients of the target-minus-source empirical kernel witness."""

import torch
import torch.nn.functional as F


def witness(x, refs, family, p):
    """Return the gradient of the mean kernel similarity to one reference set.

    x has shape (tokens, features), and refs has shape (references, features).
    Callers subtract the source result from the target result to form KAS.
    For the cosine family, refs must already contain unit-normalized rows.
    This function returns the raw gradient; callers apply direction normalization
    and steering strength separately. p contains the selected kernel parameters.
    """
    if family == "rbf":
        h = p["bandwidth"]
        weights = torch.exp(-torch.cdist(x, refs).square() / (2 * h * h))
        return (weights @ refs - weights.sum(1, keepdim=True) * x) / (len(refs) * h * h)
    if family == "quadratic":
        return (2 * (x @ refs.T + p["offset"])) @ refs / len(refs)
    if family == "laplacian":
        h = p["bandwidth"]
        weights = torch.exp(-torch.cdist(x, refs, p=1) / h)
        # Bound the temporary tensor of coordinate-wise signs for long TinyBench prompts.
        parts = []
        tokens = max(1, 4_000_000 // (refs.shape[0] * refs.shape[1]))
        for z, w in zip(x.split(tokens), weights.split(tokens)):
            diff = refs[None] - z[:, None]
            parts.append(
                torch.bmm(w[:, None], diff.sign_()).squeeze(1) / (len(refs) * h)
            )
        return torch.cat(parts)
    if family == "cosine":
        h = p["bandwidth"]
        unit = F.normalize(x, dim=1)
        sim = (unit @ refs.T).clamp(-1, 1)
        weights = torch.exp((sim - 1) / h)
        return (weights @ refs - (weights * sim).sum(1, keepdim=True) * unit) / (
            len(refs) * h * x.norm(dim=1, keepdim=True).clamp_min(1e-12)
        )
    if family == "rq":
        h = p["bandwidth"]
        alpha = p["alpha"]
        dist2 = (
            x.square().sum(1, keepdim=True)
            + refs.square().sum(1)[None]
            - 2 * (x @ refs.T)
        ).clamp_min(0)
        weights = (1 + dist2 / (2 * alpha * h * h)).pow(-alpha - 1)
        return (weights @ refs - weights.sum(1, keepdim=True) * x) / (h * h * len(refs))
    raise ValueError(family)


def configs(source, target):
    """Build the existing six-candidate grid for each kernel family.

    Distance and dot-product scales are estimated from the pooled source and
    target references. Candidate order is preserved because selection can use
    that order to break ties.
    """
    refs = torch.cat([source, target])
    i, j = torch.triu_indices(len(refs), len(refs), offset=1, device=refs.device)

    def median(a):
        return a[a > 0].median().item()

    unit = F.normalize(refs, dim=1)
    dots = (refs @ refs.T)[i, j]
    dot = median(dots.abs())
    l1 = median(torch.cdist(refs, refs, p=1)[i, j])
    l2 = median(torch.cdist(refs, refs)[i, j])
    angle = median((1 - (unit @ unit.T)[i, j]).clamp_min(0))
    multipliers = [0.125, 0.25, 0.5, 1, 2, 4]
    return dict(
        rbf=[dict(scale=s, bandwidth=l2 * s) for s in multipliers],
        quadratic=[
            dict(offset=c) for c in [0, 1, 0.01 * dot, 0.1 * dot, dot, 10 * dot]
        ],
        laplacian=[dict(scale=s, bandwidth=l1 * s) for s in multipliers],
        cosine=[dict(scale=s, bandwidth=angle * s) for s in multipliers],
        rq=[
            dict(alpha=a, scale=s, bandwidth=l2 * s)
            for a in [0.5, 1, 2]
            for s in [0.5, 1]
        ],
    )


def check():
    """Compare all five analytical kernel gradients with PyTorch autograd."""
    gen = torch.Generator().manual_seed(9)
    x = torch.randn(3, 7, generator=gen, dtype=torch.float64, requires_grad=True)
    r = torch.randn(5, 7, generator=gen, dtype=torch.float64)
    for family, p in [
        ("rbf", {"bandwidth": 2}),
        ("quadratic", {"offset": 0.4}),
        ("laplacian", {"bandwidth": 3}),
        ("cosine", {"bandwidth": 0.5}),
        ("rq", {"alpha": 0.5, "bandwidth": 2}),
    ]:
        h = p.get("bandwidth", 1)
        if family == "rbf":
            k = torch.exp(-(x[:, None] - r).square().sum(-1) / (2 * h * h))
        elif family == "quadratic":
            k = (x @ r.T + p["offset"]).square()
        elif family == "laplacian":
            k = torch.exp(-(x[:, None] - r).abs().sum(-1) / h)
        elif family == "cosine":
            k = torch.exp((F.normalize(x) @ F.normalize(r).T - 1) / h)
        else:
            k = (1 + (x[:, None] - r).square().sum(-1) / (2 * p["alpha"] * h * h)).pow(
                -p["alpha"]
            )
        grad = torch.autograd.grad(k.mean(1).sum(), x)[0]
        torch.testing.assert_close(
            witness(x, F.normalize(r) if family == "cosine" else r, family, p), grad
        )
