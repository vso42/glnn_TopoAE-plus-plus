"""Offline CPF inputs and splits for the released GLNN benchmarks."""

from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import torch

from .prepare_data import DATA_ROOT, DATA_SHA256



def _csr(arrays, prefix):
    return sparse.csr_matrix(
        tuple(arrays[f"{prefix}_{key}"] for key in ("data", "indices", "indptr")),
        shape=tuple(arrays[f"{prefix}_shape"]),
    )


@lru_cache(maxsize=len(DATA_SHA256))
def _read_cpf(dataset, data_root):
    path = data_root / f"{dataset}.npz"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DATA_SHA256[dataset]:
            raise ValueError(f"{path} differs from the released CPF data")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            adjacency = _csr(arrays, "adj").astype(np.float32)
            features = _csr(arrays, "attr")
            targets = arrays["labels"]

    # Preserve the upstream CPF largest-component ordering of original node IDs.
    adjacency.data.fill(1)
    adjacency = adjacency + adjacency.T
    adjacency.data.fill(1)
    adjacency = adjacency.tolil()
    adjacency.setdiag(0)
    adjacency = adjacency.tocsr()
    adjacency.eliminate_zeros()
    _, component = connected_components(adjacency)
    largest = np.argsort(np.bincount(component))[-1]
    nodes = np.flatnonzero(component == largest)
    adjacency = adjacency[nodes][:, nodes] + sparse.eye(len(nodes))

    # The original DGL graph reads the normalized matrix's COO order and uses
    # only the edge endpoints. Keep that order for seeded SAGE sampling.
    inverse_degree = np.power(np.asarray(adjacency.sum(axis=1)).ravel(), -1)
    edges = (sparse.diags(inverse_degree) @ adjacency).tocoo()
    features = torch.from_numpy(features[nodes].toarray().astype(np.float32, copy=False))
    _, classes = np.unique(targets[nodes], return_inverse=True)
    labels = torch.from_numpy(classes.astype(np.int64, copy=False))
    return edges, features, labels


def load_graph_arrays(dataset, split_seed, data_root=DATA_ROOT, *, labelrate_train=20, labelrate_val=30):
    """Return GLNN's COO graph, dense features, labels and seeded CPF split."""
    if dataset not in DATA_SHA256:
        raise ValueError(f"Unsupported CPF dataset {dataset!r}")
    if labelrate_train < 1 or labelrate_val < 1:
        raise ValueError("Expected positive per-class training and validation sizes")
    edges, features, labels = _read_cpf(dataset, Path(data_root).resolve())
    y = labels.numpy()
    members = [np.flatnonzero(y == label) for label in np.unique(y)]
    if any(len(nodes) < labelrate_train + labelrate_val for nodes in members):
        raise ValueError(f"Insufficient nodes per class for the requested {dataset} split")
    rng = np.random.RandomState(split_seed)
    train = np.concatenate([rng.choice(nodes, labelrate_train, replace=False) for nodes in members])
    validation = np.concatenate([
        rng.choice(np.setdiff1d(nodes, train), labelrate_val, replace=False) for nodes in members
    ])
    test = np.setdiff1d(np.arange(len(y)), np.concatenate((train, validation)))
    return edges, features, labels, *(torch.from_numpy(indices) for indices in (train, validation, test))


def load_graph(dataset, split_seed, data_root=DATA_ROOT, *, labelrate_train=20, labelrate_val=30):
    """Build the same CPU DGL graph and split tensors as upstream load_cpf_data."""
    import dgl

    edges, features, labels, *split = load_graph_arrays(
        dataset, split_seed, data_root, labelrate_train=labelrate_train, labelrate_val=labelrate_val,
    )
    graph = dgl.graph((edges.row, edges.col), num_nodes=edges.shape[0])
    graph.ndata["feat"] = features
    return graph, labels, *split
