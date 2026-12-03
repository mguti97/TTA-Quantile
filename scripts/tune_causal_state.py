"""Tune the causal state windows on TRAIN-split games.

Criterion: how well the state predicts the near future under constant
acceleration, p(k+h) ~ p + v h + a h^2 / 2, against the canonical smoothed
track at k+h (h = 0.2, 0.4, 0.67, 1.0 s). Also reports the 15 Hz roughness of
speed and acceleration (the jitter driver) and the fraction of valid states.

    python -m scripts.tune_causal_state 3812 3814 3815
"""
from __future__ import annotations
import os, sys
os.environ.setdefault("KOGNIA_DATASET", "ffpc_match")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from multiprocessing import Pool
from src.config import DT, FPS
from src.ffpc import load_ffpc_match
from src.pipeline.cleaning import clean_track
from src.pipeline.causal_state import causal_state

HS = (0.2, 0.4, 0.67, 1.0)
WV = (0.2, 0.3, 0.5, 0.7, 1.0)
WA = (0.5, 0.7, 1.0, 1.5, 2.0)


def one(gid):
    m = load_ffpc_match(gid); res = {}
    tracks = []
    for seg, lo, hi in m.segment_slices():
        for p in range(m.P):
            inf = m.in_field[lo:hi, p]
            if np.any(inf == 1):
                tracks.append((m.positions[lo:hi, p, :].astype(float), inf, p, seg))
    def evaluate(P, V, A, ok, ref, refok):
        out = []
        for h in HS:
            k = int(round(h * FPS)); n = len(P)
            idx = np.where(ok[:n - k] & refok[k:])[0][::3]
            pred = P[idx] + V[idx] * h + 0.5 * A[idx] * h * h
            out.append(np.hypot(*(pred - ref[idx + k]).T))
        y = lambda x: np.abs(x[::2][2:] - 2 * x[::2][1:-1] + x[::2][:-2])
        okr = ok[::2][2:] & ok[::2][1:-1] & ok[::2][:-2]
        sp = np.hypot(*V.T); am = np.hypot(*A.T)
        return out, y(sp)[okr], y(A[:, 0])[okr], ok.sum(), len(ok)
    cfgs = [("canonical SG9", None, None)] + [(f"causal v{wv} a{wa}", wv, wa) for wv in WV for wa in WA if wa >= wv]
    for name, wv, wa in cfgs:
        acc = [[] for _ in HS]; rs, ra, nok, ntot = [], [], 0, 0
        for pr, inf, p, seg in tracks:
            tr = clean_track(pr, inf, p, seg)
            if wv is None:
                P, V, A, ok = tr.pos, tr.vel, tr.acc, tr.state_valid
            else:
                P, V, A, ok = causal_state(pr, inf, wv, wa)
            refok = ~np.isnan(tr.pos[:, 0])
            if len(P) < 40: continue
            e, s1, s2, a, b = evaluate(P, V, A, ok, tr.pos, refok)
            for i in range(len(HS)): acc[i].append(e[i])
            rs.append(s1); ra.append(s2); nok += a; ntot += b
        res[name] = ([np.concatenate(a) for a in acc], np.concatenate(rs), np.concatenate(ra), nok, ntot)
    return res


if __name__ == "__main__":
    games = sys.argv[1:]
    with Pool(len(games)) as pool:
        parts = pool.map(one, games)
    names = list(parts[0])
    print(f"{'estimator':20s} " + " ".join(f"err@{h}s mean/p90" for h in HS) + "   rough speed  rough a_x   valid")
    for n in names:
        errs = [np.concatenate([p[n][0][i] for p in parts]) for i in range(len(HS))]
        rs = np.concatenate([p[n][1] for p in parts]); ra = np.concatenate([p[n][2] for p in parts])
        nok = sum(p[n][3] for p in parts); nt = sum(p[n][4] for p in parts)
        print(f"{n:20s} " + " ".join(f"{e.mean():6.3f}/{np.percentile(e, 90):5.2f}  " for e in errs)
              + f"  {rs.mean():8.3f}  {ra.mean():8.3f}  {nok / nt:6.1%}")
