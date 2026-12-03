"""Causal (past-only) kinematic state estimation.

The canonical cleaning (cleaning.py) smooths with a centred 9-frame (0.3 s)
Savitzky-Golay window and differentiates twice with np.gradient. That state
peeks ~0.13 s into the future and its acceleration is dominated by noise
(|a| p95 ~22 m/s^2 on clean PFF tracks, ~26% of frames over A_CLIP), which makes
TTA surfaces flicker frame to frame.

Here every quantity at frame k is a least-squares polynomial fit to the raw
positions of the *same continuous run* over frames k-W+1..k, evaluated at the
endpoint k (a one-sided Savitzky-Golay filter). Position/velocity and
acceleration use separate windows: acceleration needs a longer one. A frame is a
valid state only when the run already has `wa` frames of history there, plus
the same physical clipping as the canonical pipeline.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import savgol_coeffs

from ..config import A_CLIP, DT, DV_CLIP, V_CLIP
from .cleaning import _find_runs

# defaults in seconds (tuned on train-split games by scripts/tune_causal_state.py)
CAUSAL_WV_S = 1.0
CAUSAL_WA_S = 2.0
CAUSAL_ORDER = 2


def _frames(sec: float) -> int:
    n = int(round(sec / DT))
    return n if n % 2 == 1 else n + 1        # odd only for symmetry with SG conventions


def endpoint_fit(x: np.ndarray, w: int, order: int, deriv: int) -> np.ndarray:
    """One-sided SG on a (n, 2) run: out[k] uses x[k-w+1..k]; NaN for k < w-1."""
    out = np.full(x.shape, np.nan)
    if len(x) < w:
        return out
    c = savgol_coeffs(w, order, deriv=deriv, delta=DT, pos=w - 1, use="dot")
    win = sliding_window_view(x, w, axis=0)          # (n-w+1, 2, w)
    out[w - 1:] = win @ c
    return out


def causal_state(pos_raw: np.ndarray, in_field: np.ndarray, wv_s: float = CAUSAL_WV_S,
                 wa_s: float = CAUSAL_WA_S, order: int = CAUSAL_ORDER):
    """Past-only (pos, vel, acc, valid) for one (player, segment) track, aligned
    to the segment-local frame index like CleanTrack."""
    L = pos_raw.shape[0]
    wv, wa = _frames(wv_s), _frames(wa_s)
    valid_raw = (in_field == 1) & ~np.isnan(pos_raw[:, 0])
    pos = np.full((L, 2), np.nan); vel = pos.copy(); acc = pos.copy()
    ok = np.zeros(L, bool)
    for a, b in _find_runs(valid_raw, pos_raw):
        seg = pos_raw[a:b].astype(float)
        if len(seg) < max(wv, wa):
            continue
        p = endpoint_fit(seg, wv, order, 0)
        v = endpoint_fit(seg, wv, order, 1)
        acc_ = endpoint_fit(seg, wa, order, 2)
        have = ~np.isnan(p[:, 0]) & ~np.isnan(acc_[:, 0])
        sp = np.hypot(v[:, 0], v[:, 1]); am = np.hypot(acc_[:, 0], acc_[:, 1])
        dv = np.r_[0.0, np.hypot(*np.diff(v, axis=0).T)]
        good = have & (sp <= V_CLIP) & (am <= A_CLIP) & ~(dv > DV_CLIP)
        pos[a:b], vel[a:b], acc[a:b] = p, v, acc_
        ok[a:b] = good
    return pos, vel, acc, ok


# ---------------------------------------------------------------------------------------------
# Inference-time state (rendering / live use). Training uses only frames with ok=True from
# causal_state(); at inference every on-pitch player needs *some* state every frame, so frames
# without a trustworthy fit fall back to "motion unknown" instead of using an implausible fit.
MODE_REST, MODE_VEL, MODE_FULL, MODE_IMPLAUSIBLE = 0, 1, 2, 3


def causal_inference_state(pos_raw: np.ndarray, in_field: np.ndarray, wv_s: float = CAUSAL_WV_S,
                           wa_s: float = CAUSAL_WA_S, order: int = CAUSAL_ORDER):
    """Past-only (pos, vel, acc, mode) for every frame of one (player, segment) track.

    Per frame, by history h = frames since the current jump-free run started (+1):
      h < wv                      -> MODE_REST: raw position, v = a = 0 (no motion history yet)
      fitted |v| > V_CLIP or a
        |dv| > DV_CLIP jump       -> MODE_IMPLAUSIBLE: raw position, v = a = 0, and the run restarts
                                     after this frame (MODE_REST until wv frames of new history).
                                     A one-sided fit cannot tell an identity slide from a sprint
                                     start until the state is physically impossible; the history
                                     before it may belong to another player, so it is discarded.
      wv <= h < wa                -> MODE_VEL: fitted position and velocity, a = 0
      otherwise                   -> MODE_FULL: fitted state, |a| clamped to A_CLIP
    Frames not on the pitch are NaN. History only: frame k never depends on frames > k.
    """
    L = pos_raw.shape[0]
    wv, wa = _frames(wv_s), _frames(wa_s)
    valid_raw = (in_field == 1) & ~np.isnan(pos_raw[:, 0])
    pos = np.full((L, 2), np.nan); vel = np.zeros((L, 2)); acc = np.zeros((L, 2))
    mode = np.full(L, -1, np.int8)
    runs = list(_find_runs(valid_raw, pos_raw))
    while runs:
        a, b = runs.pop()
        seg = pos_raw[a:b].astype(float)
        pos[a:b] = seg; mode[a:b] = MODE_REST
        if len(seg) < wv:
            continue
        p = endpoint_fit(seg, wv, order, 0); v = endpoint_fit(seg, wv, order, 1)
        ac = endpoint_fit(seg, wa, order, 2)
        sp = np.hypot(v[:, 0], v[:, 1])
        dv = np.r_[0.0, np.hypot(*np.diff(v, axis=0).T)]
        hv = ~np.isnan(p[:, 0])
        badi = np.flatnonzero(hv & ((sp > V_CLIP) | (dv > DV_CLIP)))
        stop = len(seg) if len(badi) == 0 else badi[0]
        if stop < len(seg):
            # implausible state: possible identity slide -> earlier history may belong to someone else;
            # mark this frame and restart the run right after it (rest until wv frames of new history)
            mode[a + stop] = MODE_IMPLAUSIBLE
            if a + stop + 1 < b:
                runs.append((a + stop + 1, b))
        good = hv.copy(); good[stop:] = False
        ha = good & ~np.isnan(ac[:, 0])
        am = np.hypot(ac[:, 0], ac[:, 1])
        ac = ac * np.minimum(1.0, A_CLIP / np.maximum(np.nan_to_num(am), 1e-9))[:, None]
        sl = slice(a, b)
        pos[sl][good] = p[good]; vel[sl][good] = v[good]; acc[sl][ha] = ac[ha]
        mode[sl][good] = MODE_VEL; mode[sl][ha] = MODE_FULL
    return pos, vel, acc, mode
