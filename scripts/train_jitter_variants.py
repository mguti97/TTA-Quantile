"""Train one cell of the estimator x feature study on the paired dataset.

    python -m scripts.train_jitter_variants --pairs data/.../jitter_pairs_v0.5_a1.npz \
        --state causal --feat trel [--noacc] [--seed 42]

state: canon (centred SG9 + np.gradient, as published) | causal (past-only fit)
feat:  hdg (canonical heading-frame MLP) | trel (TargetRelTTAModel)
Trains on the COMMON pairs (both estimators valid and both pass the SUVAT
filter), match split as build_dataset, canonical recipe (tau, area_lam 0.01).
Saves outputs/<ds>/jitter_study/<state>_<feat>[_noacc]_s<seed>.pt and a test
report (.json) with pinball / coverage overall, by horizon and by speed.
"""
from __future__ import annotations
import argparse, json, os, sys
os.environ.setdefault("KOGNIA_DATASET", "ffpc_match")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from src.config import AREA_LAM, OUTPUTS_DIR, PINBALL_TAU
from src.model.loss import pinball_loss
from src.model.mlp import TargetRelTTAModel, TTAModel
from src.model.train import save_model, train
from src.pipeline.features import transform
from scripts.build_dataset import _assign_keys


def features(d, est, sel, noacc):
    e = {"canon": "c", "causal": "k"}[est]
    X = transform(d[f"{e}_pos"][sel], d[f"{e}_vel"][sel], d[f"{e}_acc"][sel], d["tgt"][sel])["X"]
    if noacc:
        X[:, 4:6] = 0.0
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--state", choices=("canon", "causal"), required=True)
    ap.add_argument("--feat", choices=("hdg", "trel"), required=True)
    ap.add_argument("--noacc", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau", type=float, default=PINBALL_TAU)
    ap.add_argument("--area-lam", type=float, default=AREA_LAM)
    args = ap.parse_args()

    d = dict(np.load(args.pairs))
    sel = d["c_pass"] & d["k_pass"]
    split = _assign_keys(d["match"][sel].astype(np.int64))
    X = features(d, args.state, sel, args.noacc); y = d["label"][sel].astype(np.float32)
    tr, va, te = split == 0, split == 1, split == 2
    print(f"common pairs {sel.sum():,} of {sel.size:,} | train {tr.sum():,} val {va.sum():,} test {te.sum():,}")
    dev = torch.device("cuda")
    if args.feat == "trel":
        cls = lambda in_dim, **kw: TargetRelTTAModel(in_dim, use_acc=not args.noacc, **kw)
    else:
        cls = TTAModel
    model, best, _ = train(X[tr], y[tr], X[va], y[va], device=dev, tau=args.tau,
                           area_lam=args.area_lam, seed=args.seed, model_cls=cls)
    tag = f"{args.state}_{args.feat}{'_noacc' if args.noacc else ''}_s{args.seed}"
    out = OUTPUTS_DIR / os.environ.get("KOGNIA_JITTER_OUT", "jitter_study") / f"{tag}.pt"
    save_model(model, out)

    model.eval()
    with torch.no_grad():
        pred = np.concatenate([model(torch.from_numpy(X[te][i:i + 2_000_000]).to(dev)).cpu().numpy()
                               for i in range(0, te.sum(), 2_000_000)])
    yt = y[te]
    v = np.hypot(*d[{"canon": "c", "causal": "k"}[args.state] + "_vel"][sel][te].T)
    rep = {"tag": tag, "best_val": best, "n_test": int(te.sum()),
           "pinball": pinball_loss(torch.from_numpy(pred), torch.from_numpy(yt), tau=args.tau).item(),
           "coverage": float(np.mean(pred <= yt)),
           "mae_over": float(np.mean(np.maximum(yt - pred, 0)))}
    for lo, hi in ((0, 1.5), (1.5, 3), (3, 5), (5, 8.1)):
        m = (yt >= lo) & (yt < hi)
        rep[f"coverage_dt{lo}-{hi}"] = float(np.mean(pred[m] <= yt[m]))
    for lo, hi in ((0, 1), (1, 2.5), (2.5, 5), (5, 99)):
        m = (v >= lo) & (v < hi)
        rep[f"coverage_v{lo}-{hi}"] = float(np.mean(pred[m] <= yt[m]))
        rep[f"pinball_v{lo}-{hi}"] = pinball_loss(torch.from_numpy(pred[m]), torch.from_numpy(yt[m]), tau=args.tau).item()
    json.dump(rep, open(out.with_suffix(".json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
