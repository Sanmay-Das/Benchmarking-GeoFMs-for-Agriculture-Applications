"""Segmentation: train, select on validation, predict and score the test region."""

import json
import math
import platform
import subprocess
import time
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from harness import data as D
from harness.decoders import Segmenter

import seg_metrics as M

NUM_CLASSES = 13


def seed_all(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp_dtype(precision):
    if precision == "16-mixed":
        return torch.float16
    if precision == "bf16-mixed":
        return torch.bfloat16
    return None


def confusion(pred, y):
    v = y >= 0
    idx = NUM_CLASSES * y[v] + pred[v]
    return torch.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


@torch.no_grad()
def evaluate(model, loader, device, dtype):
    model.eval()
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            out = model(x)
        cm += confusion(out.argmax(1), y)
    return M.metrics_from_confusion(cm.cpu().numpy())


def blend_window(size):
    w = np.sin(np.linspace(0, math.pi, size + 2)[1:-1])
    return np.outer(w, w).astype(np.float32)


@torch.no_grad()
def predict_region(model, ds, device, dtype, batch_size):
    model.eval()
    coords = [D.chip_coords(n) for n in ds.names]
    r0 = min(r for r, _ in coords)
    c0 = min(c for _, c in coords)
    size = D.SOURCE_SIZE
    H = max(r for r, _ in coords) - r0 + size
    W = max(c for _, c in coords) - c0 + size
    acc = np.zeros((NUM_CLASSES, H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)
    win = blend_window(size)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=4)
    k = 0
    for x, _ in loader:
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            prob = model(x.to(device)).float().softmax(1).cpu().numpy()
        for p in prob:
            r, c = coords[k]
            k += 1
            acc[:, r - r0:r - r0 + size, c - c0:c - c0 + size] += p * win
            wsum[r - r0:r - r0 + size, c - c0:c - c0 + size] += win
    pred = acc.argmax(0).astype(np.uint8)
    pred[wsum == 0] = M.NO_PREDICTION
    return pred, coords, (r0, c0)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(D.ROOT),
                                       text=True).strip()
    except Exception:
        return None


def package_versions(adapter):
    out = {}
    for name in ["torch", "numpy"] + [r.split(">")[0].split("=")[0].split("<")[0]
                                      for r in adapter.requires]:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def run_seg(adapter, state, mode, seed, out_dir, max_epochs=None, workers=8):
    recipe = adapter.resolved_recipe(mode)
    if max_epochs:
        recipe["epochs"] = min(recipe["epochs"], max_epochs)
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = amp_dtype(recipe["precision"]) if device.type == "cuda" else None

    t_start = time.time()
    regions = D.state_regions(state)
    data_time = {r: D.fetch_region(r) for r in regions.values()}
    t_stats = time.time()
    stats = D.train_stats(regions["train"]) if adapter.norm_source == "train_region" else None
    mapper = D.BandMapper(adapter, stats)
    train_ds = D.SegChips(regions["train"], adapter, mapper, train=True)
    val_ds = D.SegChips(regions["val"], adapter, mapper)
    test_ds = D.SegChips(regions["test"], adapter, mapper)
    print("chips: train {} val {} test {}".format(len(train_ds), len(val_ds), len(test_ds)))

    bs = recipe["batch_size"]
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=workers,
                          drop_last=True, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=bs, num_workers=workers)

    stats_seconds = time.time() - t_stats
    t_build = time.time()
    model = Segmenter(adapter, adapter.build(), recipe, NUM_CLASSES).to(device)
    build_seconds = time.time() - t_build
    params = [p for p in model.parameters() if p.requires_grad]
    opt_cls = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[recipe["optimizer"]]
    opt = opt_cls(params, lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    if recipe["scheduler"] == "plateau":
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
        train_loss = total / max(n, 1)
        sched.step(val["mIoU"]) if recipe["scheduler"] == "plateau" else sched.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_mIoU": val["mIoU"]})
        print("epoch {:3d}  loss {:.4f}  val mIoU {:.2f}".format(epoch, train_loss, val["mIoU"]),
              flush=True)
        if val["mIoU"] > best:
            best, best_epoch = val["mIoU"], epoch
            torch.save(model.state_dict(), ckpt)
    train_time = time.time() - t0

    model.load_state_dict(torch.load(ckpt, map_location=device))
    t1 = time.time()
    pred, coords, origin = predict_region(model, test_ds, device, dtype, bs)
    test = M.score_canvas(pred, test_ds.names, coords, origin, str(test_ds.dir), D.SOURCE_SIZE,
                          delta=0, mask_offset=1, pred_offset=0, gt_inner=False)
    infer_time = time.time() - t1

    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    result = {
        "task": "seg", "model": adapter.name, "state": state, "regions": regions,
        "mode": mode, "seed": seed, "recipe": recipe,
        "bands": adapter.bands, "band_strategy": adapter.band_strategy,
        "norm_source": adapter.norm_source, "mean": mapper.mean_list, "std": mapper.std_list,
        "chip_size": adapter.chip_size, "scoring": "canvas",
        "best_epoch": best_epoch, "best_val_mIoU": best,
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
    M.print_report(test, "{} {}".format(adapter.name, state))
    print("\ntime (min): download {:.1f}  extract {:.1f}  stats {:.1f}  build {:.1f}  "
          "train {:.1f}  test {:.1f}  total {:.1f}".format(
              result["download_seconds"] / 60, result["extract_seconds"] / 60,
              stats_seconds / 60, build_seconds / 60, train_time / 60, infer_time / 60,
              result["total_seconds"] / 60))
    print("\nresults:", path)
    return result
