"""In-memory Torch implementation shared by local CPU tests and CUDA checks."""

import numpy as np


def evaluate(torch, leaves, t):
    if type(t) is int:
        return leaves[t]
    op = t[0]
    x = evaluate(torch, leaves, t[1])
    if op == "abs":
        return x.abs()
    z = evaluate(torch, leaves, t[2])
    if op == "product":
        return x * z
    if op == "mean":
        return (x + z) * 0.5
    if op == "spread":
        return (x - z) * 0.5
    if op == "gap":
        return (x - z).abs() * 0.5
    if op == "max":
        return torch.maximum(x, z)
    if op == "min":
        return torch.minimum(x, z)
    if op == "gate":
        return x * (1 + z) * 0.5
    if op == "shrink":
        return x / (1 + z.abs())
    raise ValueError("unknown operator")


def centered(torch, values, mask):
    # Sorted tie blocks have a common first / last location. Doubled
    # midranks are exact integers even when a block has an even length.
    ordered, index = torch.sort(torch.where(mask, values, torch.inf), dim=-1)
    start = torch.ones_like(mask)
    start[..., 1:] = ordered[..., 1:] != ordered[..., :-1]
    end = torch.roll(start, shifts=-1, dims=-1)
    width = values.size(-1)
    i = torch.arange(width, device=values.device, dtype=torch.int32)
    lo = torch.cummax(torch.where(start, i, 0), dim=-1).values
    hi = torch.cummin(torch.where(end, i, width - 1).flip(-1), dim=-1).values.flip(-1)
    result = torch.zeros_like(values)
    result.scatter_(-1, index, (lo + hi + 1 - mask.sum(dim=-1, keepdim=True)).double())
    return torch.where(mask, result, 0.0)


def calculate(torch, leaves, y, trees, min_names):
    scores = []
    for offset in range(0, len(trees), 4):
        slab = trees[offset : offset + 4]
        raw = torch.stack([evaluate(torch, leaves, t) for t in slab], dim=0)
        x = torch.round(raw * 1e12)
        target = y.unsqueeze(0).expand_as(x)
        mask = x.isfinite() & target.isfinite()
        a = centered(torch, x, mask)
        b = centered(torch, target, mask)
        cross = (a * b).sum(dim=-1)
        norm = (a.square().sum(dim=-1) * b.square().sum(dim=-1)).sqrt()
        good = (mask.sum(dim=-1) >= min_names) & (norm > 0)
        scores.append(torch.where(good, cross / norm, torch.nan).cpu().numpy())
    return np.concatenate(scores, axis=0)
