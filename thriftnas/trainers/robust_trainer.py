"""CUDA fine-tuning of a shared ThriftNAS backbone and multi-label head."""

import copy
import csv
import math
import random
import time
from itertools import islice

import numpy as np
import torch
import torch.nn.functional as F


def phase_for(epoch, training):
    """Map a zero-based epoch to the shared 1 + 4 + 2 schedule."""
    for phase in ("head", "specialized", "balanced"):
        count = training[phase + "_epochs"]
        if 0 <= epoch < count:
            return phase
        epoch -= count
    raise ValueError("Epoch outside configured schedule")


def set_phase(model, phase, training):
    """Keep the original classifier fixed while allowing its loss to reach cells."""
    model.train()
    model.backbone.eval().requires_grad_(False)
    model.backbone.drop_path_prob = training["drop_path"]
    model.presence_head.train().requires_grad_(True)
    if phase != "head":
        for cell in model.backbone.cells[-training["unfreeze_last_cells"]:]:
            cell.train().requires_grad_(True)


def mixed_loss(presence, original, targets, *, weight, samples, singles):
    """Denominators cover the whole accumulation window, including short tails."""
    if presence.shape != targets.shape or original.shape != targets.shape:
        raise ValueError("Both model outputs must match targets [batch, 10]")
    loss = F.binary_cross_entropy_with_logits(
        presence, targets, reduction="sum"
    ) / (samples * targets.size(1))
    if singles:
        mask = targets.sum(1) == 1
        ce = F.cross_entropy(original, targets.argmax(1), reduction="none")
        loss = loss + weight * (ce * mask).sum() / singles
    return loss


def distill_loss(presence, reference, *, weight, count, temperature=2.0):
    """Match the original classifier's class ranking. Pass clean images only."""
    kl = F.kl_div(F.log_softmax(presence / temperature, 1),
                  F.log_softmax(reference / temperature, 1),
                  reduction="sum", log_target=True)
    return weight * temperature**2 * kl / count


@torch.no_grad()
def update_average(pairs, decay):
    """Exponential moving average of weights and batch-norm statistics."""
    floats, counters = pairs
    torch._foreach_lerp_(*floats, 1 - decay)
    torch._foreach_copy_(*counters)


def average_pairs(average, model):
    """Matching tensors, split into averaged floats and copied integer counters."""
    pairs = list(zip(average.state_dict().values(), model.state_dict().values()))
    return [[list(side) for side in zip(*(p for p in pairs if p[0].is_floating_point() == kind))]
            for kind in (True, False)]


def condition_metrics(scores, targets, conditions, threshold):
    """Exact set match counts abstentions and extra predictions as misses."""
    truth = targets.bool()
    selected = scores >= threshold
    single = truth.sum(1) == 1
    correct = (selected == truth).all(1)
    top1 = scores.argmax(1) == targets.argmax(1)
    extra = selected.sum(1) > 1
    rows = []
    for name in sorted(set(conditions)):
        group = torch.tensor([c == name for c in conditions])
        one = group & single
        rows.append({
            "condition": name, "count": int(group.sum()),
            "exact_match": correct[group].float().mean().item(),
            "single_top1": top1[one].float().mean().item() if one.any() else None,
            "extra_label_rate": extra[one].float().mean().item() if one.any() else None,
        })
    return rows


@torch.inference_mode()
def evaluate(model, loader, threshold):
    model.eval()
    predictions, labels, groups = [], [], []
    for batch in loader:
        presence, _ = model(batch["image"].cuda(non_blocking=True))
        predictions.append(presence.sigmoid().cpu())
        labels.append(batch["target"])
        for condition, mode in zip(batch["condition"], batch["mode"]):
            if condition == "blurred_pair":
                groups.append("blurred_" + mode)
            else:
                groups.append(mode)
    return condition_metrics(torch.cat(predictions), torch.cat(labels), groups, threshold)


def learning_rates(epoch, epochs, settings):
    """Head and backbone rates. Optional cosine decay depends only on the epoch."""
    scale = 1.0
    if settings.get("cosine", False):
        scale = .5 * (1 + math.cos(math.pi * epoch / epochs))
    return settings["head_lr"] * scale, settings["backbone_lr"] * scale


def train_epoch(model, loader, optimizer, scaler, settings, teacher=None, average=None):
    iterator = iter(loader)
    total = torch.zeros((), device="cuda")
    pairs = average_pairs(average, model) if average is not None else None
    seen = updates = 0
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    while batches := list(islice(iterator, settings["accumulation_steps"])):
        samples = sum(len(b["target"]) for b in batches)
        singles = sum(int((b["target"].sum(1) == 1).sum()) for b in batches)
        cleans = sum(b["condition"].count("clean") for b in batches)
        optimizer.zero_grad(set_to_none=True)
        for batch in batches:
            images = batch["image"].cuda(non_blocking=True)
            targets = batch["target"].cuda(non_blocking=True)
            with torch.autocast("cuda", enabled=settings["amp"]):
                presence, original = model(images)
                loss = mixed_loss(presence, original, targets,
                                  weight=settings["single_loss_weight"],
                                  samples=samples, singles=singles)
                clean = [i for i, c in enumerate(batch["condition"]) if c == "clean"]
                if teacher is not None and clean:
                    clean = torch.tensor(clean, device="cuda")
                    with torch.no_grad():
                        reference = teacher(images[clean])
                    loss = loss + distill_loss(presence[clean], reference, count=cleans,
                                               weight=settings["distill_weight"])
            scaler.scale(loss).backward()
            total += loss.detach() * samples
        scaler.step(optimizer)
        scaler.update()
        if average is not None:
            update_average(pairs, settings["ema_decay"])
        seen += samples
        updates += 1
        if updates % 100 == 0:
            print(f"  {seen}/{len(loader.dataset)} images, loss={total.item()/seen:.4f}, "
                  f"{(time.perf_counter()-start)*100/updates:.1f}s/100 steps", flush=True)
    loss_value = total.item() / seen
    if not np.isfinite(loss_value):
        raise FloatingPointError("Non-finite epoch loss. Last successful checkpoint preserved.")
    return {"train_loss": loss_value, "steps": updates,
            "seconds": time.perf_counter() - start,
            "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20}


def atomic_save(state, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def rng_state():
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
            "numpy": (name, keys.tolist(), pos, has_gauss, cached)}


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])
    np.random.set_state(state["numpy"])


def pair_score(rows):
    """Exact match across all paired dev images, weighted by sample count."""
    pairs = [r for r in rows if r["condition"] not in ("clean", "blur")]
    return sum(round(r["count"] * r["exact_match"]) for r in pairs) / sum(
        r["count"] for r in pairs
    )


def fit(model, train, dev, config, output, identity, *, resume=False, teacher=None):
    """Resume at the next complete epoch. Store both end-of-phase snapshots.

    With ema_decay set, evaluation and snapshots use the averaged weights.
    """
    settings = config["training"]
    n = settings["unfreeze_last_cells"]
    if not 1 <= n <= len(model.backbone.cells):
        raise ValueError("Invalid number of backbone cells to unfreeze")
    # Register both groups once so optimizer state survives the phase transition.
    optimizer = torch.optim.AdamW([
        {"params": model.presence_head.parameters(), "lr": settings["head_lr"]},
        {"params": model.backbone.cells[-n:].parameters(), "lr": settings["backbone_lr"]},
    ], weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=settings["amp"])
    average = copy.deepcopy(model).eval() if settings.get("ema_decay") else None
    checkpoint = output / "checkpoint.pt"
    history, metrics = [], []
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["config"] != config:
            raise ValueError("Config, split or initial checkpoint changed. Use a new run.")
        model.load_state_dict(state["model_state"], strict=True)
        if average is not None:
            average.load_state_dict(state["average_state"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, metrics = state["history"], state["metrics"]
        restore_rng(state["rng"])
        del state
        write_csv(output / "history.csv", history)
        write_csv(output / "dev_metrics.csv", metrics)
        print(f"Restored {len(history)} completed epochs.")

    epochs = sum(settings[k + "_epochs"] for k in ("head", "specialized", "balanced"))
    patience = settings.get("patience", 0)
    best = max(history, key=lambda r: r["pair_score"], default=None) if patience else None
    if best and len(history) - best["epoch"] >= patience:
        print("Early stopping already reached. Use best.pt.")
        return
    for epoch in range(len(history), epochs):
        phase = phase_for(epoch, settings)
        print(f"Epoch {epoch + 1}/{epochs} ({phase})", flush=True)
        train.dataset.set_epoch(epoch)
        set_phase(model, phase, settings)
        for group, lr in zip(optimizer.param_groups, learning_rates(epoch, epochs, settings)):
            group["lr"] = lr
        tag = {"epoch": epoch + 1, "phase": phase}
        history.append({**tag, **train_epoch(model, train, optimizer, scaler, settings,
                                              teacher, average)})
        final = model if average is None else average
        rows = evaluate(final, dev, config["dev_threshold"])
        metrics.extend({**tag, **row} for row in rows)
        print("Dev exact match:", {r["condition"]: round(r["exact_match"], 3) for r in rows})
        snapshot = {**tag, "model_state": final.state_dict(), "identity": identity,
                    "config": config}
        if patience:
            score = pair_score(rows)
            history[-1]["pair_score"] = score
            if best is None or score > best["pair_score"]:
                best = history[-1]
                atomic_save(snapshot, output / "best.pt")
            print(f"Pair exact match {score:.2%}, best {best['pair_score']:.2%} "
                  f"at epoch {best['epoch']}", flush=True)
        if epoch + 1 == epochs or phase_for(epoch + 1, settings) != phase:
            if phase != "head":
                atomic_save(snapshot, output / f"{phase}.pt")
        extra = {} if average is None else {"average_state": average.state_dict()}
        atomic_save({**snapshot, **extra, "model_state": model.state_dict(),
                     "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict(), "rng": rng_state(),
                     "history": history, "metrics": metrics}, checkpoint)
        write_csv(output / "history.csv", history)
        write_csv(output / "dev_metrics.csv", metrics)
        if patience and epoch + 1 - best["epoch"] >= patience:
            print(f"Early stop after {patience} epochs without improvement. Use best.pt.")
            break
