import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import multiprocessing
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import dgl
import numpy as np
import torch

from . import graph_data, training
from .prepare_data import DATASETS
from .topology.native import DEFAULT_RIPS_LIBRARY
from .topology_batches import TopologySchedule


ROOT = Path(__file__).resolve().parents[2]
REVISION = "80d0f8ea66ad49b27336f9c02691ca16a6dc1dd2"
SEEDS = tuple(range(10))
ARMS = ("plain", "h0", "cascade", "all_pairs")
GRID = (0.01, 0.1, 1.0)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def configure():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")


def make_protocol(dataset, data_dir, device, teacher_device, benchmark):
    adjacency, features, labels, *split = graph_data.load_graph_arrays(dataset, 0, data_dir)
    return {
        "dataset": dataset, "upstream_revision": REVISION,
        "nodes": len(labels), "feature_width": features.shape[1], "classes": int(labels.max()) + 1,
        "graph_arcs_with_self_loops": adjacency.nnz, "split_counts": list(map(len, split)),
        "teacher": training.model_config(dataset, "SAGE"), "student": training.model_config(dataset, "MLP"),
        "max_epochs": 3 if benchmark else training.MAX_EPOCHS, "patience": training.PATIENCE,
        "batch_size": training.BATCH_SIZE, "topology_batch_size": 128, "hard_weight": 0.0,
        "lambda_grid": [0.1] if benchmark else list(GRID), "seeds": [0] if benchmark else list(SEEDS),
        "runtime": {"torch": str(torch.__version__), "dgl": dgl.__version__, "numpy": np.__version__,
                    "student_device": str(device), "teacher_device": str(teacher_device),
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
    }


def save_fit(path, settings, fit):
    path.mkdir(parents=True, exist_ok=True)
    record, state = fit()
    temporary = path / "checkpoint.tmp"
    torch.save({"settings": settings, "state": state}, temporary)
    temporary.replace(path / "checkpoint.pt")
    write_json(path / "fit.json", {"settings": settings, "result": record})
    return record, state


def trial_dir(directory, arm, coefficient):
    return directory / arm / f"lambda-{coefficient:g}"


def fit_group(job):
    protocol, seed, data_dir, out, cache, device, teacher_device = job
    dataset = protocol["dataset"]
    graph, labels, train, val, test = graph_data.load_graph(dataset, seed, data_dir)
    settings = {"dataset": dataset, "seed": seed}
    directory = out / dataset / f"seed-{seed}"
    fit_labels = labels.clone()
    fit_labels[test] = -1
    epochs = protocol["max_epochs"]
    teacher, saved = save_fit(directory / "teacher", {**settings, "arm": "teacher"}, lambda: training.fit_teacher(
        graph, fit_labels, train, val, protocol["teacher"], seed=seed, device=teacher_device, epochs=epochs))
    print(f"{dataset} seed {seed} teacher | val {teacher['val_accuracy']:.2%} | {teacher['seconds']:.1f}s", flush=True)
    targets = saved["log_probs"]
    if targets.shape != (protocol["nodes"], protocol["classes"]) or not torch.isfinite(targets).all():
        raise ValueError("Invalid frozen teacher scores")
    features = graph.ndata["feat"]
    adjacency, *_ = graph_data.load_graph_arrays(dataset, seed, data_dir)
    schedule = TopologySchedule(adjacency, seed=seed, cache_dir=cache, batch_size=protocol["topology_batch_size"])
    distill_ids = torch.cat((train, val, test))
    for arm in ARMS:
        for coefficient in (0.0,) if arm == "plain" else protocol["lambda_grid"]:
            trial = {**settings, "arm": arm, "coefficient": coefficient}
            student, _ = save_fit(trial_dir(directory, arm, coefficient), trial, lambda: training.fit_student(
                features, fit_labels, train, val, distill_ids, targets, protocol["student"], seed=seed, device=device,
                arm=arm, coefficient=coefficient, schedule=None if arm == "plain" else schedule, epochs=epochs))
            print(f"{dataset} seed {seed} {arm} λ={coefficient:g} | val {student['val_accuracy']:.2%} | "
                  f"epoch {student['best_epoch']}/{student['epochs']} | {student['seconds']:.1f}s", flush=True)


def summarize(protocol, data_dir, out, device):
    dataset = protocol["dataset"]
    root = out / dataset
    seeds = protocol["seeds"]
    trials = {seed: {} for seed in seeds}
    validation = {seed: {} for seed in seeds}
    selected = {seed: {"plain": 0.0} for seed in seeds}
    for seed in seeds:
        for arm in ARMS[1:]:
            candidates = []
            for coefficient in protocol["lambda_grid"]:
                path = trial_dir(root / f"seed-{seed}", arm, coefficient)
                fit = read_json(path / "fit.json")
                candidates.append({"lambda": coefficient, "val_accuracy": fit["result"]["val_accuracy"]})
            validation[seed][arm] = candidates
            selected[seed][arm] = max(candidates, key=lambda row: (row["val_accuracy"], -row["lambda"]))["lambda"]
    write_json(root / "frozen-validation.json", {"protocol": protocol, "selected": selected, "candidates": validation})

    for seed in seeds:
        _, features, labels, _, _, test = graph_data.load_graph_arrays(dataset, seed, data_dir)
        directory = root / f"seed-{seed}"
        teacher = torch.load(directory / "teacher/checkpoint.pt", weights_only=True, map_location="cpu")
        targets = teacher["state"]["log_probs"]
        trials[seed]["teacher"] = {"test_accuracy": training.accuracy(targets[test], labels[test])}
        for arm, coefficient in selected[seed].items():
            path = trial_dir(directory, arm, coefficient)
            trial = torch.load(path / "checkpoint.pt", weights_only=True, map_location="cpu")
            model = training.make_model(protocol["student"], protocol["feature_width"], protocol["classes"], device)
            model.load_state_dict(trial["state"]["model"])
            predictions = training.student_log_probs(model, features.to(device)).cpu()
            if not torch.isfinite(predictions).all():
                raise FloatingPointError(f"Nonfinite selected student predictions at {path}")
            record = read_json(path / "fit.json")["result"]
            trials[seed][arm] = {"test_accuracy": training.accuracy(predictions[test], labels[test]),
                                 "coefficient": coefficient, "val_accuracy": record["val_accuracy"],
                                 "best_epoch": record["best_epoch"], "parameters": record["parameters"]}
    scores = {}
    for arm in ("teacher", *ARMS):
        values = [trial[arm]["test_accuracy"] for trial in trials.values()]
        deltas = [value - trial["plain"]["test_accuracy"] for value, trial in zip(values, trials.values(), strict=True)]
        scores[arm] = {"mean_accuracy": mean(values), "seed_sd": np.std(values).item(),
                       "paired_change_vs_plain": mean(deltas), "paired_se": stdev(deltas) / len(deltas) ** 0.5}
        print(f"{dataset} {arm} | test {scores[arm]['mean_accuracy']:.2%}", flush=True)
    cascade_change = [row["cascade"]["test_accuracy"] - row["all_pairs"]["test_accuracy"] for row in trials.values()]
    comparison = {"protocol": protocol, "coefficients": selected, "trials": trials, "summary": scores,
                  "cascade_vs_all_pairs": {"paired_change": mean(cascade_change),
                                           "paired_se": stdev(cascade_change) / len(cascade_change) ** 0.5}}
    write_json(root / "comparison.json", comparison)
    return comparison


def main():
    parser = argparse.ArgumentParser(description="Run matched transductive GLNN students with and without topology.")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--preflight", action="store_true")
    stages.add_argument("--benchmark", action="store_true", help="Time three epochs without test scoring")
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument("--device", default="cuda:0", help="Student device")
    parser.add_argument("--teacher-device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--data", type=Path, default=graph_data.DATA_ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "transductive")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    configure()
    device = torch.device("cpu" if args.preflight else args.device)
    teacher_device = torch.device("cpu" if args.preflight else args.teacher_device)
    if any(d.type == "cuda" for d in (device, teacher_device)) and not torch.cuda.is_available():
        parser.error("CUDA PyTorch and a visible GPU are required for a CUDA device")
    if not DEFAULT_RIPS_LIBRARY.is_file():
        parser.error("Build the topology backend with python -m glnn_topology.additions.topology.native")
    data_dir, out = args.data.resolve(), args.out.resolve()
    datasets = tuple(dict.fromkeys(args.dataset or DATASETS))
    protocols = [make_protocol(name, data_dir, device, teacher_device, args.benchmark) for name in datasets]
    for protocol in protocols:
        print(f"{protocol['dataset']} | {protocol['nodes']} nodes | masks {protocol['split_counts']} | "
              f"{protocol['feature_width']} → 128 → {protocol['classes']}", flush=True)
    if args.preflight:
        return

    fit_root = out / "timing" if args.benchmark else out
    fit_root.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with TemporaryDirectory(prefix="topology-", dir=fit_root) as temporary:
            cache = Path(temporary)
            jobs = [(protocol, seed, data_dir, fit_root, cache / protocol["dataset"], device, teacher_device)
                    for protocol in protocols for seed in protocol["seeds"]]
            if args.workers > 1:
                with ProcessPoolExecutor(max_workers=args.workers, initializer=configure,
                                         mp_context=multiprocessing.get_context("spawn")) as pool:
                    list(pool.map(fit_group, jobs))
            else:
                for job in jobs:
                    fit_group(job)
        if not args.benchmark:
            comparisons = [summarize(protocol, data_dir, out, device) for protocol in protocols]
            write_json(out / "comparison.json", {row["protocol"]["dataset"]: row["summary"] for row in comparisons})


if __name__ == "__main__":
    main()
