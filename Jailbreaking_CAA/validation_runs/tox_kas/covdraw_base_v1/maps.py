"""Coordinatewise Gaussian transport with the released centroid coupling and gate."""

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from chars_release import (
    get_clusters,
    calculate_cost_matrix,
    calculate_kernel_matrix_adaptive,
    sinkhorn_knopp_single,
)

FLOOR = 1e-4


def cluster(x, k):
    if k == 1:
        return x.mean(0, keepdim=True), torch.zeros(
            len(x), dtype=torch.long, device=x.device
        )
    with threadpool_limits(limits=4):
        centers, labels, _ = get_clusters(x.double().cpu().numpy()[None], k)
    return x.new_tensor(centers[0]), torch.as_tensor(
        labels[0], device=x.device, dtype=torch.long
    )


def scales(x, labels, k):
    std, half_a, half_b, counts = [], [], [], []
    # The reference order is random. Alternating members within each fixed cluster
    # gives disjoint halves without changing cluster identities.
    for i in range(k):
        group = x[labels == i]
        counts.append(len(group))
        std.append(group.std(0, unbiased=False))
        if len(group) >= 4:
            half_a.append(group[::2].std(0, unbiased=False).clamp_min(FLOOR).log())
            half_b.append(group[1::2].std(0, unbiased=False).clamp_min(FLOOR).log())
        else:
            half_a.append(torch.full_like(std[-1], float("nan")))
            half_b.append(half_a[-1])
    return torch.stack(std), torch.stack(half_a) - torch.stack(half_b), counts


def fit_map(reps, k, diagonal, probe=None):
    a, b = reps.chunk(2)
    ca, la = cluster(a, k)
    cb, lb = cluster(b, k)
    source_n = torch.bincount(la, minlength=k).tolist()
    target_n = torch.bincount(lb, minlength=k).tolist()
    if k == 1:
        coupling = reps.new_ones(1, 1)
    else:
        p, q = np.asarray(source_n) / len(a), np.asarray(target_n) / len(b)
        cost = calculate_cost_matrix(
            ca.double().cpu().numpy()[None], cb.double().cpu().numpy()[None]
        )
        plan = sinkhorn_knopp_single(p, q, calculate_kernel_matrix_adaptive(cost)[0], k)
        assert (
            np.isfinite(plan).all()
            and max(abs(plan.sum(0) - q).max(), abs(plan.sum(1) - p).max()) < 3e-6
        )
        coupling = reps.new_tensor(plan)
    mask = (a.std(0) > FLOOR) & (b.std(0) > FLOOR)
    change = torch.zeros_like((cb[None] - ca[:, None]))
    stats = dict(source_counts=source_n, target_counts=target_n)
    if diagonal:
        s, half_s, _ = scales(a, la, k)
        t, half_t, _ = scales(b, lb, k)
        ratio = t.clamp_min(FLOOR)[None] / s.clamp_min(FLOOR)[:, None]
        valid = (torch.tensor(source_n, device=a.device)[:, None] >= 2) & (
            torch.tensor(target_n, device=a.device)[None] >= 2
        )
        change = torch.where(valid[:, :, None], ratio - 1, 0.0)
        # Transport-mass-weighted mean absolute disagreement in log(target SD/source SD).
        diff = (half_t[None] - half_s[:, None]).abs().mean(2)
        valid_mass = coupling[diff.isfinite()].sum()
        stats.update(
            source_floor_fraction=(s < FLOOR).float().mean().item(),
            target_floor_fraction=(t < FLOOR).float().mean().item(),
            translation_fallback_mass=coupling[~valid].sum().item(),
            split_half_valid_mass=valid_mass.item(),
            split_half_logratio_mae=(
                ((coupling * diff.nan_to_num()).sum() / valid_mass).item()
                if valid_mass > 0
                else None
            ),
        )
    intercept = cb[None] - ca[:, None] - change * ca[:, None]
    state = (
        ca,
        coupling.sum(1, keepdim=True),
        (coupling[:, :, None] * intercept).sum(1),
        (coupling[:, :, None] * change).sum(1) if diagonal else reps.new_empty(0),
        mask,
    )
    if probe is not None:
        weights = gates(probe, ca)
        explicit = intercept[None] + change[None] * probe[:, None, None, :]
        w = weights[:, :, None] * coupling[None]
        expected = (w[:, :, :, None] * explicit).sum((1, 2)) / w.sum((1, 2))[:, None]
        torch.testing.assert_close(
            displacement(probe, state), expected, rtol=3e-4, atol=2e-3
        )
    return state, stats


def gates(x, centers):
    if len(centers) == 1:
        return x.new_ones(len(x), 1)
    d = torch.cdist(x, centers).square()
    return (-d / d.median(1, keepdim=True).values.clamp_min(1e-20)).softmax(1)


def displacement(x, state):
    centers, mass, intercept, scale, _ = state
    if len(centers) == 1:
        return intercept.expand_as(x) if not scale.numel() else intercept + x * scale
    w = gates(x, centers)
    num = w @ intercept
    if scale.numel():
        num = num + x * (w @ scale)
    return num / (w @ mass).clamp_min(1e-20)
