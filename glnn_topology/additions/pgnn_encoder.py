from collections import deque
from copy import deepcopy
from hashlib import sha256
from operator import index
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import topology_batches
from .topology import objectives


CODE_WIDTH = 64
CODE_WIDTHS = (64, 128)
HIDDEN_WIDTHS = (256, 128)
CLOUD_SIZE = 128
WALK_STEPS = 5
DEFAULT_STEPS = 3000
LEARNING_RATE = 0.001
TOPOLOGY_WEIGHT = 1.0
ARMS = ("set_ae", "set_cascade")


class AnchorSetAutoencoder(nn.Module):
    def __init__(self, width, code_width=CODE_WIDTH):
        super().__init__()
        outer, inner = HIDDEN_WIDTHS
        self.encoder = nn.Sequential(
            nn.Linear(width, outer), nn.ReLU(), nn.BatchNorm1d(outer),
            nn.Linear(outer, inner), nn.ReLU(), nn.BatchNorm1d(inner),
            nn.Linear(inner, code_width),
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_width, inner), nn.ReLU(), nn.BatchNorm1d(inner),
            nn.Linear(inner, outer), nn.ReLU(), nn.BatchNorm1d(outer),
            nn.Linear(outer, width),
        )

    def forward(self, features):
        codes = self.encoder(features)
        return codes, self.decoder(codes)


def draw_anchor_sets(node_count, seed):
    node_count = index(node_count)
    if node_count < 2:
        raise ValueError("Anchor sets need at least two observed nodes")
    levels = node_count.bit_length() - 1
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(0,))))
    anchors = []
    for level in range(1, levels + 1):
        probability = 2.0 ** -level
        for _ in range(2 * levels):
            members = np.flatnonzero(rng.random(node_count) < probability)
            while not members.size:
                members = np.flatnonzero(rng.random(node_count) < probability)
            anchors.append(members)
    return levels, anchors


def _multisource_hops(neighbors, members):
    distances = [-1] * len(neighbors)
    frontier = deque(members.tolist())
    for node in frontier:
        distances[node] = 0
    while frontier:
        node = frontier.popleft()
        next_hop = distances[node] + 1
        for neighbor in neighbors[node]:
            if distances[neighbor] == -1:
                distances[neighbor] = next_hop
                frontier.append(neighbor)
    return distances


def anchor_set_features(graph, anchors):
    indices = graph.indices.tolist()
    offsets = graph.indptr.tolist()
    neighbors = [indices[start:stop] for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]
    features = np.empty((graph.shape[0], len(anchors)), dtype=np.float32)
    for column, members in enumerate(anchors):
        features[:, column] = _multisource_hops(neighbors, members)
    maximum = int(features.max())
    scale = maximum + 1
    unreachable = features == -1
    features[unreachable] = scale
    features /= scale
    return features, {
        "max_finite_set_hop": maximum,
        "set_scale": scale,
        "disconnected_set_pairs": int(unreachable.sum()),
        "nodes_without_reachable_set": int(unreachable.all(axis=1).sum()),
    }


def _train(arm, model, features, clouds, schedule):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    cloud_indices = torch.from_numpy(clouds).to(features.device)
    model.train()
    for step, indices in enumerate(cloud_indices):
        optimizer.zero_grad(set_to_none=True)
        batch = features[indices]
        codes, reconstructed = model(batch)
        reconstruction = F.mse_loss(reconstructed, batch)
        topology = reconstruction.new_zeros(())
        if arm == "set_cascade":
            nodes, target = schedule.batch(step)
            if not np.array_equal(nodes, clouds[step]):
                raise RuntimeError(f"Topology nodes differ from reconstruction nodes at step {step}")
            topology = objectives.topology_loss(codes, target, "cascade")
        loss = reconstruction + TOPOLOGY_WEIGHT * topology
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        codes = torch.cat([model.encoder(chunk) for chunk in features.split(4096)]).cpu().numpy()
    losses = torch.stack((loss.detach(), reconstruction.detach(), topology.detach())).cpu().tolist()
    if not np.isfinite(losses).all() or not np.isfinite(codes).all():
        raise ValueError(f"Nonfinite anchor-set autoencoder result for {arm}")
    return codes, dict(zip(("final_training_loss", "final_reconstruction_loss", "final_topology_loss"),
                           losses, strict=True))


def code_diagnostics(codes):
    centered = codes.astype(np.float64)
    centered -= centered.mean(axis=0)
    covariance = centered.T @ centered / len(centered)
    squared_trace = np.square(covariance).sum()
    return {
        "dead_columns": int((centered.std(axis=0) < 1e-6).sum()),
        "participation_ratio": float(np.trace(covariance) ** 2 / squared_trace) if squared_trace else 0.0,
    }


def walk_groups(graph, seed, steps):
    if graph.shape[0] < CLOUD_SIZE:
        raise ValueError("Walk groups need at least 128 observed nodes")
    rng = np.random.default_rng(seed)
    clouds = np.empty((steps, CLOUD_SIZE), dtype="<i8")
    offsets, edges = graph.indptr, graph.indices
    for row in clouds:
        visited = set()
        count = 0
        while count < CLOUD_SIZE:
            node = int(rng.integers(graph.shape[0]))
            for hop in range(WALK_STEPS + 1):
                if node not in visited:
                    visited.add(node)
                    row[count] = node
                    count += 1
                first, stop = offsets[node], offsets[node + 1]
                if count == CLOUD_SIZE or hop == WALK_STEPS or first == stop:
                    break
                node = int(edges[rng.integers(first, stop)])
    return clouds


def fit_anchor_set_codes(adjacency, *, seed, cache_dir, device="cpu", steps=DEFAULT_STEPS,
                         code_width=CODE_WIDTH, walk_built=False):
    seed, steps, code_width = index(seed), index(steps), index(code_width)
    if steps < 1:
        raise ValueError("Position autoencoder training requires at least one step")
    if code_width not in CODE_WIDTHS:
        raise ValueError(f"Select a position code width from {CODE_WIDTHS}")
    if walk_built and code_width != CODE_WIDTH:
        raise ValueError("Walk groups are available for 64D codes")
    device = torch.device(device)
    clouds = walk_groups(topology_batches._undirected_graph(adjacency), seed, steps) if walk_built else None
    schedule = topology_batches.TopologySchedule(
        adjacency, seed=seed, cache_dir=cache_dir, batch_size=CLOUD_SIZE, node_batches=clouds,
    )
    if clouds is None:
        cloud_rng = np.random.default_rng(seed)
        clouds = np.array([
            cloud_rng.choice(schedule.node_count, size=schedule.batch_size, replace=False)
            for _ in range(steps)
        ], dtype="<i8")
    levels, anchors = draw_anchor_sets(schedule.node_count, seed)
    width = len(anchors)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        initial = AnchorSetAutoencoder(width, code_width)
    plan = {
        "architecture": [width, *HIDDEN_WIDTHS, code_width, *reversed(HIDDEN_WIDTHS), width],
        "levels": levels,
        "sets_per_level": 2 * levels,
        "k": width,
        "anchor_set_sizes": [len(members) for members in anchors],
        "seed": seed,
        "steps": steps,
        "cloud_size": schedule.batch_size,
        "learning_rate": LEARNING_RATE,
        "topology_weight": TOPOLOGY_WEIGHT,
    }
    if walk_built:
        plan.update(cloud_sampler="walk", walk_steps=WALK_STEPS, cloud_ids_sha256=sha256(clouds.tobytes()).hexdigest())
    matrix, inputs = anchor_set_features(schedule.graph, anchors)
    features = torch.from_numpy(matrix).to(device)
    result = {"codes": {}, "metadata": {"plan": plan, "inputs": inputs, "arms": {}}}
    for arm in ARMS:
        start = perf_counter()
        codes, losses = _train(arm, deepcopy(initial).to(device), features, clouds, schedule)
        result["codes"][arm] = codes
        result["metadata"]["arms"][arm] = {
            "elapsed_seconds": perf_counter() - start,
            **losses,
            **code_diagnostics(codes),
        }
    return result
