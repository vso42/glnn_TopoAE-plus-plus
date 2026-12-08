"""Hop-distance regularizers on a sampled batch of citation-graph nodes."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .native import DEFAULT_RIPS_LIBRARY, backend


ARMS = ("h0", "cascade", "all_pairs")


@lru_cache(maxsize=None)
def _unordered_pairs(node_count):
    return np.column_stack(np.triu_indices(node_count, k=1))


def prepare_target(hops_batch, *, rips_library=None):
    """Select source families and normalize by the imputed hop diameter."""
    if torch.is_tensor(hops_batch):
        hops_batch = hops_batch.detach().cpu().numpy()
    hops = np.array(hops_batch, dtype=np.float64, copy=True)
    if (hops.ndim != 2 or hops.shape[0] < 2 or hops.shape[0] != hops.shape[1]
            or np.isnan(hops).any() or np.any(hops < 0) or np.any(hops.diagonal())
            or not np.array_equal(hops, hops.T)):
        raise ValueError("Expected a nonnegative symmetric hop matrix with zero diagonal")
    finite = np.isfinite(hops)
    if not finite.all():
        hops[~finite] = hops[finite].max() + 1.0
    left, right = _unordered_pairs(len(hops)).T
    if not np.isfinite(hops).all() or np.any(hops[left, right] <= 0):
        raise ValueError("Distinct nodes must have positive finite target distances")
    library = None if rips_library is None else str(Path(rips_library).resolve())
    selector = backend(len(hops), Path(library or DEFAULT_RIPS_LIBRARY).resolve())
    return {
        "hops": torch.from_numpy(hops),
        "scale": float(hops.max()),
        "input_families": tuple(torch.from_numpy(family) for family in selector.select(hops, strict=True)),
        "rips_library": library,
    }


def topology_loss(z_batch, target, arm):
    """Return differentiable squared distortion for one minibatch.

    H0 sums the input MST and code MST family means. The asymmetric cascade
    keeps those terms and adds the input births, deaths, and strict pivots and
    the code births and deaths. Empty families have zero contribution. The
    all-pairs control averages the residual over all unordered node pairs.
    """
    if arm not in ARMS:
        raise ValueError(f"Unrecognized topology objective {arm!r}")
    size = len(target["hops"])
    if z_batch.ndim != 2 or z_batch.shape[0] != size or not z_batch.is_floating_point():
        raise ValueError(f"Expected a floating-point matrix for {size} code vectors")
    code = torch.cdist(z_batch, z_batch, compute_mode="donot_use_mm_for_euclid_dist")
    if arm == "all_pairs":
        families = (_unordered_pairs(size),)
    else:
        selector = backend(size, Path(target["rips_library"] or DEFAULT_RIPS_LIBRARY).resolve())
        selected = selector.select(code.detach().cpu().numpy(), strict=False)
        source = target["input_families"]
        if arm == "h0":
            families = (source[0].numpy(), selected[0])
        else:
            families = (*[edges.numpy() for edges in source], *selected[:3])

    families = [edges for edges in families if len(edges)]
    pairs = np.concatenate(families)
    source_left, source_right = torch.from_numpy(pairs.astype(np.int64, copy=False).T)
    left, right = source_left.to(z_batch.device), source_right.to(z_batch.device)
    hops = target["hops"][source_left, source_right].to(device=z_batch.device, dtype=z_batch.dtype)
    counts = np.array([len(edges) for edges in families])
    weights = z_batch.new_tensor(np.repeat(1.0 / counts, counts))
    residual = (code[left, right] - hops) / target["scale"]
    return (weights * residual.square()).sum()
