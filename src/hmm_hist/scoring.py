"""Transition score of a connector: Newson–Krumm term + lambda(N) * h(P | a, b).

h is a *score*, not a route probability (plan §3.2): n(a,u,b)/N(a,b) is the share of
supporting trips that pass through u, and edge marginals do not define a distribution over
whole routes.

Locked conventions (plan §5.3):
* N(a,b) = 0                      -> history term is exactly 0 (no implicit penalty).
* connector with no inner edges   -> h uses the share of supporting trips whose inner
                                     segment was empty (they drove a then b directly).
* h <= 0 always; eps only guards log(0) for inner edges no supporting trip used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .history import PairStats

LAMBDA_MODES = ("none", "fixed", "fixed_tau", "shrink", "alt")
H_MODES = ("mean", "min", "witness")


@dataclass
class ScoreConfig:
    sigma: float = 10.0  # GPS noise (m), emission
    beta: float = 50.0  # Newson–Krumm transition scale (m)
    lam_mode: str = "none"
    lam0: float = 1.0
    alpha: float = 5.0  # shrink: N/(N+alpha); alt: 1-exp(-N/alpha)
    tau: int = 3  # fixed_tau: on only when N >= tau
    h_mode: str = "mean"
    eps: float = 1e-3

    def __post_init__(self) -> None:
        if self.lam_mode not in LAMBDA_MODES:
            raise ValueError(f"lam_mode must be one of {LAMBDA_MODES}")
        if self.h_mode not in H_MODES:
            raise ValueError(f"h_mode must be one of {H_MODES}")


def lam(N: int, cfg: ScoreConfig) -> float:
    if N <= 0 or cfg.lam_mode == "none":
        return 0.0
    if cfg.lam_mode == "fixed":
        return cfg.lam0
    if cfg.lam_mode == "fixed_tau":
        return cfg.lam0 if N >= cfg.tau else 0.0
    if cfg.lam_mode == "shrink":
        return cfg.lam0 * N / (N + cfg.alpha)
    return cfg.lam0 * (1.0 - math.exp(-N / cfg.alpha))  # alt


def h_score(inner: tuple[int, ...], st: PairStats, cfg: ScoreConfig) -> float:
    if st.N == 0:
        return 0.0
    if not inner or cfg.h_mode == "witness":
        share = st.routes.get(tuple(inner), 0) / st.N
        return math.log(cfg.eps + share)
    ratios = [st.ratio(u) for u in inner]
    r = min(ratios) if cfg.h_mode == "min" else sum(ratios) / len(ratios)
    return math.log(cfg.eps + r)


def nk_term(route_len: float, great_circle: float, beta: float) -> float:
    return -abs(route_len - great_circle) / beta


def transition_score(
    route_len: float, great_circle: float, inner: tuple[int, ...], st: PairStats, cfg: ScoreConfig
) -> float:
    s = nk_term(route_len, great_circle, cfg.beta)
    w = lam(st.N, cfg)
    if w:
        s += w * h_score(inner, st, cfg)
    return s
