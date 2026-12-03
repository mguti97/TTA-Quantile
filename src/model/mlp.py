"""MLP architecture (Section 7): 6 -> 64 -> 64 -> 1 with Softplus output.

Softplus structurally enforces Δt > 0, so the loss needs no clamping.
"""
from __future__ import annotations

import torch
from torch import nn

from ..config import HIDDEN, N_FEATURES


class TTAModel(nn.Module):
    def __init__(self, in_dim: int = N_FEATURES, hidden: int | list[int] = HIDDEN):
        super().__init__()
        widths = [hidden, hidden] if isinstance(hidden, int) else list(hidden)
        layers = []
        prev = in_dim
        for w in widths:
            layers += [nn.Linear(prev, w), nn.ReLU()]
            prev = w
        layers += [nn.Linear(prev, 1), nn.Softplus()]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TargetRelTTAModel(nn.Module):
    """TTA MLP on target-relative kinematics (jitter study, 2026-11-22).

    Consumes the canonical 6 heading-frame features
    [d/120, cos t, sin t, v/12, ax/10, ay/10] but feeds the MLP a fixed,
    non-learned re-expression in the player->target direction:

        [d/120, v_along, v_across, a_along, a_across]
        v_along  = v cos t                  v_across = v sin t
        a_along  = ax cos t + ay sin t      a_across = -ax sin t + ay cos t

    (all still normalised by 12 m/s and 10 m/s^2). These are dot/cross
    products of the true velocity/acceleration vectors with the target
    direction, so they never involve the heading angle atan2(vy, vx): the
    surface is a smooth function of (v, a) everywhere and exactly isotropic at
    v = a = 0, where the heading frame is undefined and heading noise used to
    rotate the whole surface. Drop-in: dataset, area loss and inference
    pipelines are unchanged. use_acc=False drops the two acceleration
    columns (5 -> 3 MLP inputs).

    The buffer arch_target_rel marks checkpoints of this class.
    """

    def __init__(self, in_dim: int = N_FEATURES, hidden: int | list[int] = HIDDEN,
                 use_acc: bool = True):
        super().__init__()
        assert in_dim == N_FEATURES, "target-relative model takes the 6 base features"
        self.register_buffer("arch_target_rel", torch.tensor([1.0 if use_acc else 0.0]))
        self.use_acc = use_acc
        self.mlp = TTAModel(in_dim=5 if use_acc else 3, hidden=hidden)

    @staticmethod
    def rel(x: torch.Tensor, use_acc: bool = True) -> torch.Tensor:
        d, c, s, v = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
        cols = [d, v * c, v * s]
        if use_acc:
            ax, ay = x[..., 4], x[..., 5]
            cols += [ax * c + ay * s, -ax * s + ay * c]
        return torch.stack(cols, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.rel(x, self.use_acc))


def load_any(path, map_location="cpu"):
    """Load a TTAModel or TargetRelTTAModel checkpoint (state_dict file)."""
    sd = torch.load(path, map_location=map_location)
    if "arch_target_rel" in sd:
        m = TargetRelTTAModel(use_acc=bool(sd["arch_target_rel"].item() > 0.5))
    else:
        m = TTAModel(in_dim=sd["net.0.weight"].shape[1])
    m.load_state_dict(sd)
    return m.eval()
