"""Exact L1 kernel derivatives. Tiled reductions avoid materializing token x ref x feature."""

import torch
import triton
import triton.language as tl


@triton.jit
def _distance(
    X, R, W, D: tl.constexpr, N: tl.constexpr, H, BD: tl.constexpr, BN: tl.constexpr
):
    """Compute L1 kernel weights in tiles of references and features."""
    m = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    d = tl.arange(0, BD)
    total = tl.full((BN, BD), 0, tl.float32)
    for j in range(triton.cdiv(D, BD)):
        col = j * BD + d
        x = tl.load(X + m * D + col, mask=col < D, other=0)
        r = tl.load(
            R + n[:, None] * D + col[None, :],
            mask=(n[:, None] < N) & (col[None, :] < D),
            other=0,
        )
        total += tl.abs(r - x[None, :])
    weight = tl.exp(-tl.sum(total, axis=1) / H)
    tl.store(W + m * N + n, weight, mask=n < N)


@triton.jit
def _gradient(
    X, R, W, G, D: tl.constexpr, N: tl.constexpr, H, BD: tl.constexpr, BN: tl.constexpr
):
    """Accumulate the signed target-minus-source L1 kernel gradient.

    R stores equally sized source and target sets, in that order. The first
    half contributes negatively and the second half contributes positively.
    """
    m = tl.program_id(0)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    x = tl.load(X + m * D + col, mask=col < D, other=0)
    idx = tl.arange(0, BN)
    total = tl.full((BN, BD), 0, tl.float32)
    for j in range(triton.cdiv(N, BN)):
        n = j * BN + idx
        r = tl.load(
            R + n[:, None] * D + col[None, :],
            mask=(n[:, None] < N) & (col[None, :] < D),
            other=0,
        )
        w = tl.load(W + m * N + n, mask=n < N, other=0)
        w = tl.where(n < N // 2, -w, w)
        sg = tl.where(r > x[None, :], 1.0, tl.where(r < x[None, :], -1.0, 0.0))
        total += w[:, None] * sg
    tl.store(G + m * D + col, tl.sum(total, axis=0) / ((N // 2) * H), mask=col < D)


def gradient(x, r, h):
    """Return the Laplacian KAS gradient for a batch of token activations.

    x has shape (tokens, features). r concatenates equally sized source and
    target reference sets. h is the bandwidth. Tiling avoids allocating the
    full (tokens, references, features) difference tensor.
    """
    x = x.contiguous()
    m, d = x.shape
    n = r.shape[0]
    w = torch.empty((m, n), device=x.device, dtype=torch.float)
    out = torch.empty_like(x)
    _distance[(m, triton.cdiv(n, 16))](x, r, w, d, n, h, 128, 16)
    _gradient[(m, triton.cdiv(d, 128))](x, r, w, out, d, n, h, 128, 16)
    return out
