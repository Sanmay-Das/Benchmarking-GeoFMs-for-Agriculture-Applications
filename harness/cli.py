"""python -m harness.cli {check,run} --model NAME ..."""

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "configs"))


def load_adapter(name):
    path = ROOT / "adapters" / "{}.py".format(name)
    if not path.exists():
        raise SystemExit("no adapter {}; create it with\n  cp adapters/template.py {}"
                         .format(path, path.relative_to(ROOT)))
    mod = importlib.import_module("adapters.{}".format(name))
    if not hasattr(mod, "ADAPTER"):
        raise SystemExit("{} has no ADAPTER = <class> line at the bottom".format(path))
    a = mod.ADAPTER()
    a.validate()
    if a.name != name:
        raise SystemExit("{} declares name '{}'; it must match the file name '{}'"
                         .format(path, a.name, name))
    return a


def check(args):
    import torch
    a = load_adapter(args.model)
    print("1. adapter valid")
    enc = a.build().eval()
    print("2. encoder built, params (M): {:.1f}".format(sum(p.numel() for p in enc.parameters()) / 1e6))
    x = torch.randn(2, 3, len(a.bands), a.chip_size, a.chip_size)
    with torch.no_grad():
        feats = a.forward(enc, x)
    got = [tuple(f.shape) for f in feats]
    if len(got) != len(a.out_channels) or any(g[1] != c for g, c in zip(got, a.out_channels)):
        raise SystemExit("3. forward() returned {}, out_channels says {}".format(got, a.out_channels))
    print("3. features: {}".format(got))
    print("check passed")


def run(args):
    import paths as P
    if args.task == "seg":
        from harness.seg import run_seg as run_task
    else:
        from harness.cd import run_cd as run_task
    a = load_adapter(args.model)
    out = Path(args.out) if args.out else (
        P.OUTPUT_ROOT / "harness" / args.task / "{}_{}_{}_seed{}".format(a.name, args.state, args.mode, args.seed))
    run_task(a, args.state, args.mode, args.seed, out, max_epochs=args.max_epochs, workers=args.workers)


def main():
    ap = argparse.ArgumentParser(prog="benchmark-gfm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--model", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--task", default="seg", choices=["seg", "cd"])
    r.add_argument("--state", required=True,
                   choices=["iowa", "minnesota", "north_carolina", "california"])
    r.add_argument("--mode", default="own", choices=["own", "standard"])
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--max-epochs", type=int, default=None)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--out", default=None)
    args = ap.parse_args()
    {"check": check, "run": run}[args.cmd](args)


if __name__ == "__main__":
    main()
