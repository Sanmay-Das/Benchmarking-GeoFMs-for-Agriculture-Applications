"""Change detection: train, select on validation, predict and score the test region."""

import json
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from harness import data as D
from harness.decoders import ChangeDetector
from harness.seg import amp_dtype, blend_window, git_commit, package_versions, seed_all

THRESHOLD = 0.5


def cd_metrics(cm):
    """Changed = class 1. Same arithmetic as infer_cd.py report()."""
    cm = np.asarray(cm, dtype=np.float64)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"F1": 100 * f1, "precision": 100 * prec, "recall": 100 * rec,
            "IoU_change": 100 * iou, "OA": 100 * (tp + tn) / max(cm.sum(), 1),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


@torch.no_grad()
def evaluate(model, loader, device, dtype):
    model.eval()
    cm = torch.zeros(2, 2, dtype=torch.long, device=device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            pred = model(x).float().softmax(1)[:, 1] > THRESHOLD
        v = y >= 0
        cm += torch.bincount(2 * y[v] + pred[v].long(), minlength=4).reshape(2, 2)
    return cd_metrics(cm.cpu().numpy())


@torch.no_grad()
def score_region(model, ds, device, dtype, batch_size):
    """Blend overlapping chip probabilities onto one map, threshold, score once per pixel."""
    model.eval()
    coords = [D.chip_coords(n) for n in ds.names]
    r0, c0 = min(r for r, _ in coords), min(c for _, c in coords)
    size = D.SOURCE_SIZE
    H = max(r for r, _ in coords) - r0 + size
    W = max(c for _, c in coords) - c0 + size
    acc = np.zeros((H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)
    gt = np.full((H, W), -1, dtype=np.int64)
    win = blend_window(size)
    k = 0
    for x, y in DataLoader(ds, batch_size=batch_size, num_workers=4):
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            prob = model(x.to(device)).float().softmax(1)[:, 1].cpu().numpy()
        for p, lab in zip(prob, y.numpy()):
            r, c = coords[k]
            k += 1
            sl = (slice(r - r0, r - r0 + size), slice(c - c0, c - c0 + size))
            acc[sl] += p * win
            wsum[sl] += win
            gt[sl] = lab
    covered = wsum > 0
    pred = (acc / np.maximum(wsum, 1e-8) > THRESHOLD).astype(np.int64)
    v = (gt >= 0) & covered
    out = cd_metrics(np.bincount(2 * gt[v] + pred[v], minlength=4).reshape(2, 2))
    out.update(threshold=THRESHOLD, pixels_scored=int(v.sum()))
    return out


def print_report(m, label):
    print("\n{}".format(label))
    print("-" * 40)
    for k in ("F1", "precision", "recall", "IoU_change", "OA"):
        print("{:<12}: {:6.2f}%".format(k, m[k]))
    print("TP={TP}  FP={FP}  TN={TN}  FN={FN}".format(**m))


def run_cd(adapter, state, mode, seed, out_dir, max_epochs=None, workers=8):
    recipe = adapter.resolved_recipe(mode, task="cd")
    if max_epochs:
        recipe["epochs"] = min(recipe["epochs"], max_epochs)
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = amp_dtype(recipe["precision"]) if device.type == "cuda" else None

    t_start = time.time()
    regions = D.state_regions(state)
    data_time = {r: D.fetch_region(r, "cd") for r in regions.values()}
    t_stats = time.time()
    stats = D.train_stats(regions["train"], "cd") if adapter.norm_source == "train_region" else None
    mapper = D.BandMapper(adapter, stats)
    train_ds = D.CDChips(regions["train"], adapter, mapper, train=True)
    val_ds = D.CDChips(regions["val"], adapter, mapper)
    test_ds = D.CDChips(regions["test"], adapter, mapper)
    print("chips: train {} val {} test {}".format(len(train_ds), len(val_ds), len(test_ds)))
    stats_seconds = time.time() - t_stats

    bs = recipe["batch_size"]
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=workers,
                          drop_last=True, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=bs, num_workers=workers)

    t_build = time.time()
    model = ChangeDetector(adapter, adapter.build(), recipe).to(device)
    build_seconds = time.time() - t_build
    params = [p for p in model.parameters() if p.requires_grad]
    opt_cls = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[recipe["optimizer"]]
    opt = opt_cls(params, lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    plateau = recipe["scheduler"] == "plateau"
    if plateau:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=recipe["epochs"])
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "best.pth"
    best, best_epoch, history = -1.0, -1, []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for epoch in range(recipe["epochs"]):
        model.train()
        total, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            n += 1
        val = evaluate(model, val_dl, device, dtype)
        sched.step(val["F1"]) if plateau else sched.step()
        train_loss = total / max(n, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_F1": val["F1"]})
        print("epoch {:3d}  loss {:.4f}  val F1 {:.2f}".format(epoch, train_loss, val["F1"]), flush=True)
        if val["F1"] > best:
            best, best_epoch = val["F1"], epoch
            torch.save(model.state_dict(), ckpt)
    train_time = time.time() - t0

    model.load_state_dict(torch.load(ckpt, map_location=device))
    t1 = time.time()
    test = score_region(model, test_ds, device, dtype, bs)
    infer_time = time.time() - t1

    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    result = {
        "task": "cd", "model": adapter.name, "state": state, "regions": regions,
        "mode": mode, "seed": seed, "recipe": recipe,
        "bands": adapter.bands, "band_strategy": adapter.band_strategy,
        "norm_source": adapter.norm_source, "mean": mapper.mean_list, "std": mapper.std_list,
        "chip_size": adapter.chip_size, "scoring": "canvas", "fusion": "f2023 - f2024",
        "best_epoch": best_epoch, "best_val_F1": best,
        "test": test, "history": history,
        "params_total": sum(p.numel() for p in model.parameters()),
        "params_trainable": sum(p.numel() for p in params),
        "data": data_time,
        "download_seconds": sum(v["download_seconds"] for v in data_time.values()),
        "extract_seconds": sum(v["extract_seconds"] for v in data_time.values()),
        "stats_seconds": stats_seconds, "build_seconds": build_seconds,
        "train_seconds": train_time, "infer_seconds": infer_time,
        "total_seconds": time.time() - t_start,
        "gpu": gpu, "gpu_hours": train_time / 3600 if gpu else 0.0,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if gpu else None,
        "host": platform.node(), "commit": git_commit(), "packages": package_versions(adapter),
    }
    path = out_dir / "results.json"
    path.write_text(json.dumps(result, indent=2))
    print_report(test, "{} cd {}".format(adapter.name, state))
    print("\ntime (min): download {:.1f}  extract {:.1f}  stats {:.1f}  build {:.1f}  "
          "train {:.1f}  test {:.1f}  total {:.1f}".format(
              result["download_seconds"] / 60, result["extract_seconds"] / 60,
              stats_seconds / 60, build_seconds / 60, train_time / 60, infer_time / 60,
              result["total_seconds"] / 60))
    print("results:", path)
    return result
