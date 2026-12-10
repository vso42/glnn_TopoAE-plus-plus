import argparse
from dataclasses import dataclass
import fcntl
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import dgl
import numpy as np
from scipy import sparse
import torch

from . import graph_data, pgnn_encoder, training
from .prepare_data import POSITION_DATASETS
from .run import REVISION, ROOT, SEEDS, configure, read_json, save_fit, write_json
from .topology.native import DEFAULT_RIPS_LIBRARY


DATASETS = POSITION_DATASETS
ARMS = ("plain", "set_ae", "set_cascade")
SCALES = (0.3, 1.0)
UNSEEN_FRACTION = 0.2


@dataclass(frozen=True)
class PositionSplit:
    graph: dgl.DGLGraph
    adjacency: sparse.csr_matrix
    features: torch.Tensor
    labels: torch.Tensor
    observed: torch.Tensor
    train: torch.Tensor
    validation: torch.Tensor
    test_observed: torch.Tensor
    test_unseen: torch.Tensor
    query_neighbors: sparse.csr_matrix


def edge_matrix(graph):
    source, target = graph.edges(order="eid")
    return sparse.csr_matrix(
        (np.ones(len(source), dtype=np.float32), (source.numpy(), target.numpy())),
        shape=(graph.num_nodes(), graph.num_nodes()),
    )


def prepare_split(dataset, seed, data):
    graph, labels, train, validation, test = graph_data.load_graph(dataset, seed, data)
    features = graph.ndata["feat"]
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(test), generator=rng)
    cutoff = int(UNSEEN_FRACTION * len(test))
    test_unseen, remaining = test[order[:cutoff]], test[order[cutoff:]]
    if not len(test_unseen) or not len(remaining):
        raise ValueError("The inductive split needs both observed and unseen test nodes")
    observed = torch.cat((train, validation, remaining))
    observed_graph = dgl.node_subgraph(graph, observed)
    if not torch.equal(observed_graph.ndata[dgl.NID], observed):
        raise ValueError("DGL changed the observed node order")
    local = torch.arange(len(observed))
    end_validation = len(train) + len(validation)
    return PositionSplit(
        observed_graph, edge_matrix(observed_graph), features, labels, observed, local[:len(train)],
        local[len(train):end_validation], local[end_validation:], test_unseen,
        edge_matrix(graph)[test_unseen.numpy()][:, observed.numpy()],
    )


def standardize_positions(codes, count, code_width=pgnn_encoder.CODE_WIDTH):
    codes = np.asarray(codes, dtype=np.float32)
    if codes.shape != (count, code_width) or not np.isfinite(codes).all():
        raise ValueError("Expected one finite position code per observed node")
    center = codes.mean(axis=0, dtype=np.float64)
    dev = codes.std(axis=0, dtype=np.float64)
    return torch.from_numpy(((codes - center) / np.where(dev > 1e-12, dev, 1)).astype(np.float32))


def unseen_positions(query_neighbors, positions):
    counts = query_neighbors.getnnz(axis=1)
    sums = query_neighbors @ positions.numpy()
    # Queries without observed neighbours get a zero code.
    return torch.from_numpy((sums / np.maximum(counts, 1)[:, None]).astype(np.float32))


def position_features(features, positions, scale):
    return features if positions is None else torch.cat((features, scale * positions), dim=1)


def trial_path(directory, arm, scale):
    return directory / arm / f"scale-{scale:g}"


def fit_group(dataset, seed, args, protocol, out):
    split = prepare_split(dataset, seed, args.data)
    directory = out / dataset / f"seed-{seed}"
    fit_labels = torch.full((len(split.observed),), -1, dtype=split.labels.dtype)
    labeled = torch.cat((split.train, split.validation))
    fit_labels[labeled] = split.labels[split.observed[labeled]]
    features = split.graph.ndata["feat"]
    teacher_config = training.model_config(dataset, "SAGE")
    student_config = training.model_config(dataset, "MLP")
    epochs = protocol["epochs"]
    settings = {"dataset": dataset, "seed": seed, "epochs": epochs}
    teacher, state = save_fit(directory / "teacher", {**settings, "model": teacher_config}, lambda: training.fit_teacher(
        split.graph, fit_labels, split.train, split.validation, teacher_config,
        seed=seed, device=args.teacher_device, epochs=epochs,
    ))
    print(f"{dataset} seed={seed} teacher val={teacher['val_accuracy']:.2%} "
          f"elapsed={teacher['seconds']:.1f}s", flush=True)
    targets = state["log_probs"]
    classes = int(fit_labels.max()) + 1
    if targets.shape != (len(features), classes) or not torch.isfinite(targets).all():
        raise ValueError("Invalid frozen teacher targets")
    code_width = protocol["code_width"]
    with TemporaryDirectory(dir=directory) as cache:
        encoded = pgnn_encoder.fit_anchor_set_codes(
            split.adjacency, seed=seed, cache_dir=cache,
            device=args.device, steps=protocol["encoder_steps"], code_width=code_width,
            walk_built=args.walk_groups,
        )
    positions = {
        arm: standardize_positions(encoded["codes"][arm], len(features), code_width) for arm in ARMS[1:]
    }
    distill = torch.cat((split.train, split.validation, split.test_observed))
    candidates = {}
    for arm in ARMS:
        codes = positions.get(arm)
        candidates[arm] = []
        for scale in (0.0,) if arm == "plain" else SCALES:
            path = trial_path(directory, arm, scale)
            trial_settings = {**settings, "arm": arm, "scale": scale, "model": student_config}
            if args.walk_groups and codes is not None:
                trial_settings.update(code_width=code_width, cloud_sampler="walk",
                                      cloud_ids_sha256=encoded["metadata"]["plan"]["cloud_ids_sha256"])
            result, _ = save_fit(path, trial_settings, lambda: training.fit_student(
                position_features(features, codes, scale), fit_labels, split.train, split.validation,
                distill, targets, student_config, seed=seed, device=args.device, arm="plain",
                coefficient=0.0, epochs=epochs,
            ))
            candidates[arm].append({"scale": scale, "result": result})
            print(f"{dataset} seed={seed} {arm} scale={scale:g} val={result['val_accuracy']:.2%} "
                  f"elapsed={result['seconds']:.1f}s", flush=True)

    selected = {arm: max(trials, key=lambda trial: (trial["result"]["val_accuracy"], -trial["scale"]))
                for arm, trials in candidates.items()}
    selection = {**settings, "selected": selected,
                 "validation_candidates": candidates, "code_metadata": encoded["metadata"]}
    write_json(directory / "selection.json", selection)
    if args.benchmark:
        return None

    score_ids = torch.cat((split.test_unseen, split.observed[split.test_observed]))
    test_features, test_labels = split.features[score_ids], split.labels[score_ids]
    cutoff = len(split.test_unseen)
    arms = {}
    for arm, trial in selected.items():
        test_positions = None
        if arm != "plain":
            codes = positions[arm]
            test_positions = torch.cat((unseen_positions(split.query_neighbors, codes), codes[split.test_observed]))
        scale = trial["scale"]
        inputs = position_features(test_features, test_positions, scale).to(args.device)
        path = trial_path(directory, arm, scale) / "checkpoint.pt"
        model = training.make_model(student_config, inputs.shape[1], classes, args.device)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["state"]["model"])
        predictions = training.student_log_probs(model, inputs).cpu()
        if not torch.isfinite(predictions).all():
            raise FloatingPointError(f"Invalid test predictions at {path}")
        arms[arm] = {
            **trial["result"], "scale": scale,
            "test_accuracy": training.accuracy(predictions[:cutoff], test_labels[:cutoff]),
            "observed_test_accuracy": training.accuracy(predictions[cutoff:], test_labels[cutoff:]),
        }
    report = {
        "dataset": dataset, "seed": seed, "setting": "inductive", "teacher": teacher, "arms": arms,
        "training_nodes": len(split.train), "validation_nodes": len(split.validation),
        "observed_nodes": len(split.observed), "test_nodes": cutoff, "observed_test_nodes": len(split.test_observed),
        "code_metadata": encoded["metadata"],
    }
    write_json(directory / "results.json", report)
    return report


def summarize(rows):
    summary = {}
    for dataset in dict.fromkeys(row["dataset"] for row in rows):
        group = [row for row in rows if row["dataset"] == dataset]
        summary[dataset] = {}
        for split, metric in (("unseen", "test_accuracy"), ("observed", "observed_test_accuracy")):
            scores = {arm: [100 * row["arms"][arm][metric] for row in group] for arm in ARMS}
            differences = {}
            for control in ("plain", "set_ae"):
                delta = [a - b for a, b in zip(scores["set_cascade"], scores[control], strict=True)]
                differences[control] = {"mean": mean(delta), "se": stdev(delta) / len(delta) ** 0.5
                                        if len(delta) > 1 else None,
                                        "wins": sum(value > 0 for value in delta), "n": len(delta)}
            summary[dataset][split] = {"accuracy": {arm: mean(values) for arm, values in scores.items()},
                                       "differences": differences}
            print(f"{dataset} {split} | " + " | ".join(
                f"{arm} {mean(values):.2f}%" for arm, values in scores.items()
            ), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Compare fixed P-GNN anchor-set position encoders on inductive GLNN splits.")
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--data", type=Path, default=graph_data.DATA_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--code-width", type=int, choices=pgnn_encoder.CODE_WIDTHS,
                        default=pgnn_encoder.CODE_WIDTH)
    parser.add_argument("--walk-groups", action="store_true", help="Build 64D training groups from five-step walks")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--teacher-device", default="cpu")
    parser.add_argument("--benchmark", action="store_true", help="Run three encoder steps and epochs without test scoring")
    args = parser.parse_args()
    if args.walk_groups and args.code_width != pgnn_encoder.CODE_WIDTH:
        parser.error("--walk-groups requires a 64D code")
    if args.out is None:
        name = f"pgnn-paper-{args.code_width}d"
        args.out = ROOT / "runs" / (name + "-walk-groups" if args.walk_groups else name)
    datasets = list(dict.fromkeys(args.dataset or (("cora",) if args.benchmark else DATASETS)))
    seeds = args.seeds or ([0] if args.benchmark else list(SEEDS))
    if len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2**32 for seed in seeds):
        parser.error("Use distinct seeds from 0 through 2^32 − 1")
    for device in (args.device, args.teacher_device):
        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA PyTorch and a visible GPU are required for a CUDA device")
    if not DEFAULT_RIPS_LIBRARY.is_file():
        parser.error("Build the topology library with python -m glnn_topology.additions.topology.native")
    configure()
    protocol = {
        "method": "pgnn-anchor-sets-paper-encoder", "upstream_revision": REVISION, "setting": "inductive",
        "datasets": datasets, "seeds": seeds, "unseen_test_fraction": UNSEEN_FRACTION,
        "epochs": 3 if args.benchmark else training.MAX_EPOCHS,
        "encoder_steps": 3 if args.benchmark else pgnn_encoder.DEFAULT_STEPS,
        "position_scales": list(SCALES), "code_width": args.code_width, "hard_label_weight": 0.0,
        "batch_size": training.BATCH_SIZE, "patience": training.PATIENCE,
        "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "dgl": dgl.__version__,
                    "device": args.device, "teacher_device": args.teacher_device},
    }
    if args.walk_groups:
        protocol.update(cloud_sampler="walk", walk_steps=pgnn_encoder.WALK_STEPS)
    out = args.out / "benchmark" if args.benchmark else args.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol_path = out / "protocol.json"
        if (protocol_path.is_file()
                and read_json(protocol_path).get("cloud_sampler", "uniform") != protocol.get("cloud_sampler", "uniform")):
            parser.error("Choose an output directory for this group sampler")
        write_json(protocol_path, protocol)
        rows = [fit_group(dataset, seed, args, protocol, out) for dataset in datasets for seed in seeds]
        if not args.benchmark:
            write_json(out / "per-seed.json", rows)
            write_json(out / "summary.json", summarize(rows))


if __name__ == "__main__":
    main()
