import torch
import torch.nn.functional as F


def grid(source, target):
    """Build router parameter candidates from the pooled reference scale."""
    refs = torch.cat((source, target))
    i, j = torch.triu_indices(len(refs), len(refs), 1, device=refs.device)
    dots = (refs @ refs.T)[i, j].abs()
    dot = dots[dots > 0].median().item()
    return {
        "rbf": [dict(scale=s) for s in [1, 0.5, 0.25, 0.125, 0.0625, 0.03125]],
        "quadratic": [
            dict(offset=c) for c in [0, 1, 0.01 * dot, 0.1 * dot, dot, 10 * dot]
        ],
        "laplacian": [dict(scale=s) for s in [0.125, 0.25, 0.5, 1, 2, 4]],
        "cosine": [dict(scale=s) for s in [0.125, 0.25, 0.5, 1, 2, 4]],
        "rq": [dict(shape=a, scale=s) for a in [0.5, 1, 2] for s in [0.5, 1]],
    }


class Router:
    """Route each activation to the cluster shifts saved after OT coupling."""

    def __init__(self, state, device):
        """Load source centroids, transported row masses, and weighted shifts."""
        self.centers = state["source_centroids"].to(device)
        self.unit_centers = F.normalize(self.centers, dim=-1)
        self.mass = state["row_masses"].to(device)
        self.weighted = state["row_weighted_shifts"].to(device)
        self.shifts = self.weighted / self.mass[:, None]

    def features(self, x, family):
        """Compute dot products or median-scaled distances to source centroids."""
        if family == "quadratic":
            return x @ self.centers.T
        if family == "cosine":
            dist = (1 - F.normalize(x, dim=-1) @ self.unit_centers.T).clamp_min(0)
        elif family == "laplacian":
            dist = torch.cdist(x, self.centers, p=1)
        else:
            dist = torch.cdist(x, self.centers).square()
        return dist / dist.median(dim=-1, keepdim=True).values.clamp_min(1e-12)

    def shift(self, x, family, p):
        """Mix transported cluster shifts using the requested kernel router."""
        if family == "rbf" and p["scale"] == 1:
            d2 = torch.cdist(x, self.centers, p=2).square()
            median = d2.median(dim=1, keepdim=True).values.clamp_min(1e-12)
            k = torch.exp(-d2 / (2.0 * median))
            return (k @ self.weighted) / (k @ self.mass).clamp_min(
                torch.finfo(torch.float32).tiny
            )[:, None]
        z = self.features(x, family)
        if family == "quadratic":
            sim = (z + p["offset"]).square()
            w = sim * self.mass
            denom = w.sum(-1, keepdim=True)
            weights = torch.where(denom > 0, w / denom.clamp_min(1e-30), self.mass)
        else:
            s = p["scale"]
            if family == "rbf":
                logk = -z / (2 * s * s)
            elif family in ("cosine", "laplacian"):
                logk = -z / s
            else:
                shape = p["shape"]
                logk = -shape * torch.log1p(z / (2 * shape * s * s))
            weights = (self.mass.log() + logk).softmax(dim=-1)
        return weights @ self.shifts

    def hook(self, family, p, alpha):
        """Build a residual-block output hook, preserving tuple output structure."""
        if not alpha:
            return None

        def hook_fn(module, args, output):
            x = output[0] if isinstance(output, tuple) else output
            flat = x.float().reshape(-1, x.shape[-1])
            y = (flat + alpha * self.shift(flat, family, p)).reshape_as(x).to(x.dtype)
            return (y, *output[1:]) if isinstance(output, tuple) else y

        return hook_fn
