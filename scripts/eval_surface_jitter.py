"""Temporal jitter of TTA surfaces on held-out tracking (jitter study, 2026-11-22).

Samples random 10 s windows from the given games, estimates every on-pitch
player's state each frame with the estimator that matches the checkpoint, and
scores the per-player surface on a 1 m pitch grid:

  J2    mean |T(t+1) - 2T(t) + T(t-1)| at 15 fps over cells with T < 5 s
        (0 for any surface that evolves linearly in time; seconds)
  flips mean area (m^2) per 15 fps frame whose home/away race sign flips

States: canon = clean_track (centred SG9 + np.gradient), acc := 0 where the
state fails clipping (the published inference policy; players with no smoothed
position are dropped); causal = causal_state, acc clamped to A_CLIP, players
without enough history get v = a = 0. SUVAT on the same states is the
physics floor.

    python -m scripts.eval_surface_jitter --games 3813 3820 --ckpt a.pt:canon b.pt:causal ...
"""
from __future__ import annotations
import argparse, os, sys
os.environ.setdefault("KOGNIA_DATASET", "ffpc_match")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from scipy.ndimage import gaussian_filter

from src.config import A_CLIP, FPS
from src.ffpc import load_ffpc_match
from src.model.mlp import load_any
from src.pipeline.causal_state import causal_inference_state
from src.pipeline.cleaning import clean_track
from src.pipeline.features import transform
from src.pipeline.suvat import suvat_time

WIN = int(round(10 * FPS)); DEV = "cuda"
xs = np.arange(-52, 52.1, 1.0); ys = np.arange(-33.5, 33.6, 1.0)
GX, GY = np.meshgrid(xs, ys, indexing="ij"); CELLS = np.stack([GX.ravel(), GY.ravel()], 1)


def states(m, lo, hi, k0, est):
    """(T, n, 2) pos/vel/acc over frames k0..k0+WIN of segment [lo,hi), plus team, present-mask."""
    n = m.P; T = WIN
    P = np.full((T, n, 2), np.nan); V = np.zeros((T, n, 2)); A = np.zeros((T, n, 2))
    for p in range(n):
        inf = m.in_field[lo:hi, p]
        if not np.all(inf[k0:k0 + T] == 1):
            continue
        pr = m.positions[lo:hi, p, :].astype(float)
        if est == "canon":
            tr = clean_track(pr, inf, p, 0)
            P[:, p] = tr.pos[k0:k0 + T]; V[:, p] = np.nan_to_num(tr.vel[k0:k0 + T])
            A[:, p] = np.where(tr.state_valid[k0:k0 + T, None], np.nan_to_num(tr.acc[k0:k0 + T]), 0.0)
        else:
            kp, kv, ka, _ = causal_inference_state(pr, inf)
            P[:, p] = kp[k0:k0 + T]; V[:, p] = kv[k0:k0 + T]; A[:, p] = ka[k0:k0 + T]
    return P, V, A


@torch.no_grad()
def surf(model, P, V, A):
    T, n = P.shape[:2]; C = len(CELLS); out = np.full((T, n, C), np.nan, np.float32)
    for t in range(0, T, 2):                      # 15 fps cadence
        for p in range(n):
            if np.isnan(P[t, p, 0]):
                continue
            f = transform(np.tile(P[t, p], (C, 1)), np.tile(V[t, p], (C, 1)), np.tile(A[t, p], (C, 1)), CELLS)
            if model == "suvat":
                out[t, p] = suvat_time(f["v"], f["cos_t"], f["d"])
            else:
                out[t, p] = model(torch.from_numpy(f["X"]).to(DEV)).cpu().numpy()
    return out[::2]


def scores(T, team):
    mk = T < 5
    m3 = mk[1:-1] & mk[2:] & mk[:-2]
    J2 = np.abs(T[2:] - 2 * T[1:-1] + T[:-2])[m3]
    Tm = T.reshape(T.shape[0], T.shape[1], len(xs), len(ys))
    with np.errstate(all="ignore"):
        D = np.nanmin(Tm[:, team == 0], 1) - np.nanmin(Tm[:, team == 1], 1)
    D = np.stack([gaussian_filter(np.nan_to_num(x), 1, mode="nearest") for x in D])
    flips = (np.sign(D[1:]) != np.sign(D[:-1])).sum(axis=(1, 2)) * 1.0
    return J2, flips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True, help="path:canon|causal or suvat:canon|causal")
    ap.add_argument("--windows", type=int, default=6, help="random windows per game")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    res = {c: ([], []) for c in args.ckpt}
    models = {}
    for c in args.ckpt:
        path = c.rsplit(":", 1)[0]
        models[c] = "suvat" if path == "suvat" else load_any(path).to(DEV)
    for g in args.games:
        m = load_ffpc_match(g)
        segs = [s for s in m.segment_slices() if s[2] - s[1] > WIN + 400]
        for _ in range(args.windows):
            seg, lo, hi = segs[rng.integers(len(segs))]
            k0 = int(rng.integers(200, hi - lo - WIN - 1))
            cache = {}
            for c in args.ckpt:
                est = c.rsplit(":", 1)[1]
                if est not in cache:
                    cache[est] = states(m, lo, hi, k0, est)
                P, V, A = cache[est]
                J2, fl = scores(surf(models[c], P, V, A), m.team_id)
                res[c][0].append(J2); res[c][1].append(fl)
        print(f"game {g} done", flush=True)
    print(f"\n{'checkpoint:estimator':70s} {'J2 mean':>8s} {'J2 p95':>7s} {'flips m2/frame':>15s}")
    for c, (j, f) in res.items():
        j = np.concatenate(j); f = np.concatenate(f)
        print(f"{c:70s} {j.mean():8.4f} {np.percentile(j, 95):7.3f} {f.mean():15.1f}")


if __name__ == "__main__":
    main()
