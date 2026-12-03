"""Paired dataset for the state-estimator / feature study (jitter, 2026-11-22).

For every match, every (segment, player) track and every STATE_STRIDE-th
segment-local frame, store BOTH state estimates (canonical centred SG9 +
np.gradient from cleaning.clean_track, and the causal one from
causal_state.causal_state) with their validity, plus N_RANDOM_HORIZONS future
targets. Differences from build_dataset.py, all needed to compare estimators on
identical (state, target) pairs:
  * horizons are drawn per FRAME (a fixed table per segment-local stride frame),
    not positionally over the valid states, so changing the estimator does not
    reshuffle the targets;
  * targets/labels always come from the canonical smoothed track (labels never
    depend on the state estimator);
  * the SUVAT label filter is evaluated for each estimator and stored as flags;
    the trainer selects the common subset.

    KOGNIA_DATASET=ffpc_match python -m scripts.build_jitter_dataset [--wv 0.5 --wa 1.0] [--games ...]
Writes data/ffpc_match/processed/jitter_pairs_v<wv>_a<wa>.npz
"""
from __future__ import annotations
import argparse, os, sys
os.environ.setdefault("KOGNIA_DATASET", "ffpc_match")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multiprocessing import Pool
import numpy as np

from src.config import (FPS, HORIZON_MAX_F, HORIZON_MIN_F, N_RANDOM_HORIZONS, PROCESSED_DIR,
                        SEED, STATE_STRIDE)
from src.ffpc import available_game_ids, load_ffpc_match
from src.pipeline.causal_state import causal_state
from src.pipeline.cleaning import clean_track
from src.pipeline.features import transform
from src.pipeline.suvat import suvat_time

F32 = np.float32


def build_match(args):
    match_idx, gid, wv, wa = args
    m = load_ffpc_match(gid)
    cols = {k: [] for k in ("frame", "player", "segment", "label", "tgt",
                            "c_pos", "c_vel", "c_acc", "c_ok", "k_pos", "k_vel", "k_acc", "k_ok")}
    for seg, lo, hi in m.segment_slices():
        L = hi - lo
        sf = np.arange(0, L, STATE_STRIDE)
        for p in range(m.P):
            inf = m.in_field[lo:hi, p]
            if not np.any(inf == 1):
                continue
            pr = m.positions[lo:hi, p, :].astype(float)
            tr = clean_track(pr, inf, p, seg)
            kp, kv, ka, kok = causal_state(pr, inf, wv, wa)
            # frame-keyed horizon table: row i belongs to frame sf[i], whatever is valid
            rng = np.random.default_rng(SEED + 1009 * int(p) + int(seg) + 100_003 * match_idx)
            offs = rng.integers(HORIZON_MIN_F, HORIZON_MAX_F + 1, size=(len(sf), N_RANDOM_HORIZONS))
            use = tr.state_valid[sf] | kok[sf]
            si = np.repeat(sf[use], N_RANDOM_HORIZONS)
            ti = si + offs[use].ravel()
            keep = ti < L
            si, ti = si[keep], ti[keep]
            keep = ~np.isnan(tr.pos[ti, 0])
            si, ti = si[keep], ti[keep]
            if si.size == 0:
                continue
            cols["frame"].append(lo + si); cols["player"].append(np.full(si.size, p))
            cols["segment"].append(np.full(si.size, seg)); cols["label"].append((ti - si) / FPS)
            cols["tgt"].append(tr.pos[ti])
            cols["c_pos"].append(tr.pos[si]); cols["c_vel"].append(tr.vel[si]); cols["c_acc"].append(tr.acc[si])
            cols["c_ok"].append(tr.state_valid[si])
            cols["k_pos"].append(kp[si]); cols["k_vel"].append(kv[si]); cols["k_acc"].append(ka[si])
            cols["k_ok"].append(kok[si])
    out = {k: np.concatenate(v) for k, v in cols.items()}
    # SUVAT label filter per estimator (+ d > 0 guard); invalid states -> flag False
    for e in ("c", "k"):
        ok = out[f"{e}_ok"]
        P = np.nan_to_num(out[f"{e}_pos"]); V = np.nan_to_num(out[f"{e}_vel"])
        A = np.nan_to_num(out[f"{e}_acc"])
        tf = transform(P, V, A, out["tgt"])
        out[f"{e}_pass"] = ok & (tf["d"] > 1e-6) & (out["label"] >= suvat_time(tf["v"], tf["cos_t"], tf["d"]))
    out["match"] = np.full(out["label"].size, match_idx, np.int16)
    for k in list(out):
        if out[k].dtype == np.float64:
            out[k] = out[k].astype(F32)
    print(f"[{match_idx}] {gid}: {out['label'].size:,} pairs | canon ok {out['c_ok'].mean():.1%} "
          f"causal ok {out['k_ok'].mean():.1%} | both pass {(out['c_pass'] & out['k_pass']).mean():.1%}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wv", type=float, default=1.0)
    ap.add_argument("--wa", type=float, default=2.0)
    ap.add_argument("--games", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", default="", help="suffix for the output file")
    args = ap.parse_args()
    games = args.games or available_game_ids()
    jobs = [(i, g, args.wv, args.wa) for i, g in enumerate(games)]
    with Pool(min(args.workers, len(jobs))) as pool:
        parts = pool.map(build_match, jobs)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"jitter_pairs_v{args.wv:g}_a{args.wa:g}{args.tag}.npz"
    np.savez(path, recording_ids=np.array(games), **out)
    print(f"{len(games)} matches, {out['label'].size:,} pairs -> {path}")


if __name__ == "__main__":
    main()
