"""Released GLNN models with a training-only topology term on the student."""

import hashlib
from pathlib import Path
import random
import time

import dgl
import numpy as np
import torch
from torch.nn import functional as F
import yaml

from ..original_glnn.models import Model
from .topology.objectives import topology_loss


ORIGINAL_GLNN = Path(__file__).resolve().parents[1] / "original_glnn"
BATCH_SIZE = 512
MAX_EPOCHS = 200
PATIENCE = 50


def model_config(dataset, kind):
    config = yaml.safe_load((ORIGINAL_GLNN / "train.conf.yaml").read_text())
    return {"norm_type": "none", **config["global"], **config[dataset][kind], "model_name": kind}


def make_model(config, features, classes, device):
    return Model({**config, "feat_dim": features, "label_dim": classes, "device": device})


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dgl.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def state_on_cpu(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def fingerprint_tensors(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors.items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def accuracy(log_probabilities, labels):
    return (log_probabilities.argmax(dim=1) == labels).float().mean().item()


def load_teacher_log_probs(model, eval_loader, features):
    model.eval()
    with torch.no_grad():
        return model.inference(eval_loader, features).log_softmax(dim=1)


def fit_teacher(graph, labels, train, val, config, *, seed, device, epochs=MAX_EPOCHS):
    set_seed(seed)
    feats = graph.ndata["feat"].to(device)
    labels = labels.to(device)
    model = make_model(config, feats.shape[1], int(labels.max()) + 1, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    set_seed(seed)
    graph.create_formats_()
    fanout = [int(part) for part in config["fan_out"].split(",")]
    train_loader = dgl.dataloading.DataLoader(
        graph, train, dgl.dataloading.MultiLayerNeighborSampler(fanout), batch_size=BATCH_SIZE,
        shuffle=True, drop_last=False, num_workers=0,
    )
    eval_loader = dgl.dataloading.DataLoader(
        graph, torch.arange(graph.num_nodes()), dgl.dataloading.MultiLayerFullNeighborSampler(1),
        batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0,
    )
    best_accuracy, best_epoch = -1.0, 0
    sync(device)
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for inputs, outputs, blocks in train_loader:
            logits = model([block.int().to(device) for block in blocks], feats[inputs])
            loss = F.nll_loss(logits.log_softmax(dim=1), labels[outputs])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        predictions = load_teacher_log_probs(model, eval_loader, feats)
        val_accuracy = accuracy(predictions[val], labels[val])
        if val_accuracy >= best_accuracy:
            best_accuracy, best_epoch = val_accuracy, epoch
            best_model = state_on_cpu(model)
            best_targets = predictions.cpu().clone()
        if epoch - best_epoch >= PATIENCE:
            break
    if not torch.isfinite(best_targets).all():
        raise FloatingPointError("Nonfinite teacher log probabilities")
    sync(device)
    return ({"val_accuracy": best_accuracy, "best_epoch": best_epoch, "epochs": epoch,
             "seconds": time.perf_counter() - start, "parameters": sum(p.numel() for p in model.parameters())},
            {"model": best_model, "log_probs": best_targets})


@torch.no_grad()
def student_log_probs(model, features):
    model.eval()
    return torch.cat([model(None, batch).log_softmax(dim=1) for batch in features.split(BATCH_SIZE)])


def soft_updates(model, optimizer, features, targets, distill_ids, *, arm, coefficient, schedule, step):
    """Shuffle 512-node KD batches as in GLNN, then add the matched topology cloud."""
    num_batches = max(1, len(distill_ids) // BATCH_SIZE)
    order = torch.randperm(len(distill_ids))[:num_batches * BATCH_SIZE].view(num_batches, -1)
    for local in order:
        ids = distill_ids[local]
        out = model(None, features[ids]).log_softmax(dim=1)
        loss = F.kl_div(out, targets[ids], reduction="batchmean", log_target=True)
        if schedule is not None:
            nodes, target = schedule.batch(step)
            # Stop at the affine layer to preserve the distillation dropout sequence.
            index = torch.as_tensor(nodes, dtype=torch.long, device=features.device)
            hidden = model.encoder.layers[0](features[index])
            loss = loss + coefficient * topology_loss(hidden, target, arm)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        step += 1
    return step, loss.detach()


def fit_student(features, labels, train, val, distill_ids, teacher_targets, config, *, seed, device,
                arm, coefficient, schedule=None, epochs=MAX_EPOCHS):
    if (arm == "plain") != (schedule is None) or (arm == "plain") != (coefficient == 0):
        raise ValueError("Use a positive coefficient and topology schedule for a regularized student")
    set_seed(seed)
    features = features.to(device)
    labels = labels.to(device)
    targets = teacher_targets.to(device).detach()
    model = make_model(config, features.shape[1], targets.shape[1], device)
    initialization = fingerprint_tensors(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    set_seed(seed)
    best_accuracy, best_epoch, step = -1.0, 0, 0
    sync(device)
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        hard_ids = train[torch.randperm(len(train))]
        hard_out = model(None, features[hard_ids]).log_softmax(dim=1)
        # Released GLNN executes this Adam step even with --lamb=0.
        zero_weight_nll = 0.0 * F.nll_loss(hard_out, labels[hard_ids])
        optimizer.zero_grad()
        zero_weight_nll.backward()
        optimizer.step()
        step, loss = soft_updates(model, optimizer, features, targets, distill_ids, arm=arm,
                                  coefficient=coefficient, schedule=schedule, step=step)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite student objective at epoch {epoch} for {arm}")
        val_accuracy = accuracy(student_log_probs(model, features[val]), labels[val])
        if val_accuracy >= best_accuracy:
            best_accuracy, best_epoch = val_accuracy, epoch
            best_model = state_on_cpu(model)
        if epoch - best_epoch >= PATIENCE:
            break
    if not all(torch.isfinite(tensor).all() for tensor in best_model.values()):
        raise FloatingPointError("Nonfinite student weights")
    sync(device)
    return ({"val_accuracy": best_accuracy, "best_epoch": best_epoch, "epochs": epoch, "soft_updates": step,
             "initialization_sha256": initialization, "seconds": time.perf_counter() - start,
             "parameters": sum(p.numel() for p in model.parameters())}, {"model": best_model})
