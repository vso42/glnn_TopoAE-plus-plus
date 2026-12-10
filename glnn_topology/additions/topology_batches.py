import fcntl
from hashlib import sha256
from operator import index
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
import torch

from .topology.native import DEFAULT_RIPS_LIBRARY
from .topology.objectives import prepare_target


DISCONNECTED = np.iinfo(np.uint16).max
SOURCE_BLOCK_SIZE = 128
TARGET_BLOCK_SIZE = 32
INPUT_FAMILIES = 4


def _undirected_graph(adjacency):
    graph = sparse.csr_matrix(adjacency, dtype=np.bool_, copy=True)
    if graph.shape[0] != graph.shape[1] or not 2 <= graph.shape[0] < DISCONNECTED:
        raise ValueError("Expected a square graph with a uint16-representable node count")
    graph = graph.maximum(graph.T)
    graph.setdiag(False)
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def _publish(path, build):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", suffix=path.suffix,
                                delete=False) as stream:
            temporary = Path(stream.name)
        try:
            build(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class TopologySchedule:
    def __init__(self, adjacency, *, seed, cache_dir, batch_size=128,
                 rips_library=DEFAULT_RIPS_LIBRARY, node_batches=None):
        if batch_size < 2:
            raise ValueError("Topology batches need at least two nodes")
        self.graph = _undirected_graph(adjacency)
        self.node_count = self.graph.shape[0]
        self.batch_size = min(batch_size, self.node_count)
        self.rips_library = Path(rips_library).resolve()
        # The caller gives each graph its own cache directory for this run.
        self.cache_dir = Path(cache_dir).resolve()
        self.target_dir = self.cache_dir / f"batch-{self.batch_size}-seed-{seed}"
        self._rng = np.random.default_rng(seed)
        self._node_batches = []
        self._fixed_batches = None
        if node_batches is not None:
            nodes = np.asarray(node_batches)
            if (nodes.ndim != 2 or not len(nodes) or nodes.shape[1] != self.batch_size
                    or not np.issubdtype(nodes.dtype, np.integer) or nodes.min() < 0
                    or nodes.max() >= self.node_count or np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0)):
                raise ValueError("Expected groups of distinct observed nodes")
            self._fixed_batches = nodes.astype("<u2")
            digest = sha256(self._fixed_batches.tobytes()).hexdigest()
            self.target_dir = self.target_dir / digest
        self._distances = None
        self._cached_block = -1
        self._target_block = None

    def _hop_matrix(self):
        if self._distances is not None:
            return self._distances
        path = self.cache_dir / "distances.npy"
        shape = (self.node_count, self.node_count)

        def write_distances(temporary):
            mapped = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint16, shape=shape)
            for start in range(0, self.node_count, SOURCE_BLOCK_SIZE):
                stop = min(start + SOURCE_BLOCK_SIZE, self.node_count)
                block = dijkstra(self.graph, directed=True, indices=np.arange(start, stop), unweighted=True)
                block[~np.isfinite(block)] = DISCONNECTED
                mapped[start:stop] = block.astype(np.uint16)
            mapped.flush()

        if not path.is_file():
            _publish(path, write_distances)
        distances = np.load(path, mmap_mode="r", allow_pickle=False)
        if distances.shape != shape or distances.dtype != np.uint16:
            raise ValueError(f"Invalid hop-distance cache {path}")
        self._distances = distances
        return distances

    def _nodes_for_block(self, block):
        start = TARGET_BLOCK_SIZE * block
        stop = start + TARGET_BLOCK_SIZE
        if self._fixed_batches is not None:
            return self._fixed_batches[start:stop]
        while len(self._node_batches) < stop:
            self._node_batches.append(self._rng.choice(self.node_count, size=self.batch_size, replace=False))
        return np.asarray(self._node_batches[start:stop], dtype=np.uint16)

    def _build_target_block(self, temporary, node_batches):
        distances = self._hop_matrix()
        hop_batches = np.empty((len(node_batches), self.batch_size, self.batch_size), dtype=np.uint16)
        offsets = np.empty((len(node_batches), INPUT_FAMILIES + 1), dtype=np.int64)
        edge_batches = []
        cursor = 0
        for step, nodes in enumerate(node_batches):
            hops = distances[np.ix_(nodes, nodes)].astype(np.float64)
            hops[hops == DISCONNECTED] = np.inf
            target = prepare_target(hops, rips_library=self.rips_library)
            hop_batches[step] = target["hops"].numpy()
            offsets[step, 0] = cursor
            for family, edges in enumerate(target["input_families"], start=1):
                edge_batches.append(edges.numpy())
                cursor += len(edges)
                offsets[step, family] = cursor
        edge_dtype = np.uint8 if self.batch_size <= 256 else np.uint16
        np.savez_compressed(temporary, nodes=node_batches, hops=hop_batches, offsets=offsets,
                            edges=np.concatenate(edge_batches).astype(edge_dtype))

    def _load_target_block(self, block):
        if block == self._cached_block:
            return self._target_block
        path = self.target_dir / f"steps-{block * TARGET_BLOCK_SIZE}.npz"
        expected_nodes = self._nodes_for_block(block)
        if not path.is_file():
            _publish(path, lambda temporary: self._build_target_block(temporary, expected_nodes))
        with np.load(path, allow_pickle=False) as cache:
            nodes, hops, offsets, edges = (cache[name] for name in ("nodes", "hops", "offsets", "edges"))
        if (not np.array_equal(nodes, expected_nodes) or hops.dtype != np.uint16
                or hops.shape != (len(expected_nodes), self.batch_size, self.batch_size)
                or offsets.shape != (len(expected_nodes), INPUT_FAMILIES + 1)
                or offsets.dtype != np.int64 or edges.ndim != 2 or edges.shape[1] != 2
                or edges.dtype != (np.uint8 if self.batch_size <= 256 else np.uint16)
                or offsets[0, 0] != 0 or offsets[-1, -1] != len(edges)
                or np.any(np.diff(offsets.reshape(-1)) < 0)
                or np.any(offsets[:, 1] - offsets[:, 0] != self.batch_size - 1)
                or np.any(offsets[:, 2] - offsets[:, 1] != offsets[:, 3] - offsets[:, 2])
                or (edges.size and int(edges.max()) >= self.batch_size)):
            raise ValueError(f"Invalid topology-batch cache {path}")
        self._cached_block = block
        self._target_block = nodes, hops, offsets, edges
        return self._target_block

    def batch(self, step):
        step = index(step)
        if step < 0:
            raise ValueError("Topology batch steps are zero-based")
        if self._fixed_batches is not None and step >= len(self._fixed_batches):
            raise IndexError("No fixed topology group for this step")
        block, offset = divmod(step, TARGET_BLOCK_SIZE)
        nodes, hops, offsets, edges = self._load_target_block(block)
        matrix = hops[offset].astype(np.float64)
        endpoints = offsets[offset]
        families = tuple(torch.from_numpy(edges[start:stop].astype(np.int32))
                         for start, stop in zip(endpoints[:-1], endpoints[1:], strict=True))
        target = {"hops": torch.from_numpy(matrix), "scale": float(matrix.max()),
                  "input_families": families, "rips_library": str(self.rips_library)}
        return nodes[offset].astype(np.int64), target
