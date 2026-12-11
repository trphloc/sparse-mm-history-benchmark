"""Route-level metrics.

* ``edge_prf``   — set-based precision/recall/F over directed edge ids. Kept only to relate
                   to the EFM paper's edge-level P/R/F (which the legacy code computed on
                   lists with duplicates).
* ``length_prf`` — primary metric: length-weighted precision/recall/F on edge multisets
                   (an edge driven twice counts twice). Partial first/last edges are counted
                   in full on both sides, so the endpoint convention cancels out.
* ``route_mismatch_fraction`` — Newson–Krumm style (len(missing) + len(extra)) / len(gt).
* ``order_prf``  — order-aware variant of ``length_prf`` (amendment 05): the overlap is the
                   length of a longest common subsequence of the two ordered edge sequences,
                   each common edge weighted by its length. Since a common subsequence is a
                   sub-multiset of the multiset intersection, order F <= length F.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .graph import RoadGraph


def _prf(tp: float, n_pred: float, n_gt: float) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred > 0 else 0.0
    r = tp / n_gt if n_gt > 0 else 0.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f


def edge_prf(pred, gt) -> tuple[float, float, float]:
    sp, sg = set(pred), set(gt)
    return _prf(len(sp & sg), len(sp), len(sg))


def length_prf(graph: RoadGraph, pred, gt) -> tuple[float, float, float]:
    cp, cg = Counter(pred), Counter(gt)
    L = graph.edge_len
    tp = sum(min(c, cg[e]) * L[e] for e, c in cp.items() if e in cg)
    return _prf(
        float(tp),
        float(sum(c * L[e] for e, c in cp.items())),
        float(sum(c * L[e] for e, c in cg.items())),
    )


def route_mismatch_fraction(graph: RoadGraph, pred, gt) -> float:
    cp, cg = Counter(pred), Counter(gt)
    L = graph.edge_len
    missing = sum((cg[e] - min(cg[e], cp.get(e, 0))) * L[e] for e in cg)
    extra = sum((cp[e] - min(cp[e], cg.get(e, 0))) * L[e] for e in cp)
    total = sum(c * L[e] for e, c in cg.items())
    return float((missing + extra) / total) if total > 0 else 0.0


def weighted_lcs(a, b, w_b) -> float:
    """Maximum total weight of a common subsequence of sequences ``a`` and ``b``.

    ``w_b[j]`` is the weight of ``b[j]`` (a matched pair has the weight of its ``b`` element; with
    edge ids both sides carry the same edge length). Row-wise DP vectorised with a running max:
    D[i, j] = max(D[i-1, j], D[i, j-1], D[i-1, j-1] + w_j [a_i == b_j]); since D[i, .] is
    non-decreasing in j, D[i, j] = max_{k <= j} max(D[i-1, k], D[i-1, k-1] + w_k [a_i == b_k]).
    O(len(a) * len(b)) time, O(len(b)) memory.
    """
    if len(a) == 0 or len(b) == 0:
        return 0.0
    bb = np.asarray(b)
    w = np.asarray(w_b, dtype=float)
    prev = np.zeros(len(bb) + 1)
    for x in a:
        cand = prev.copy()
        hit = bb == x
        if hit.any():
            diag = np.where(hit, prev[:-1] + w, -np.inf)
            cand[1:] = np.maximum(prev[1:], diag)
        prev = np.maximum.accumulate(cand)
    return float(prev[-1])


def order_prf(graph: RoadGraph, pred, gt) -> tuple[float, float, float]:
    """Length-weighted P/R/F with the overlap restricted to a common subsequence (edge order kept).

    ``pred`` and ``gt`` are edge ids in travel order (a disconnected prediction is its segments
    concatenated in time order, as returned by the matcher). Endpoint edges count in full, as in
    ``length_prf``. Empty prediction or reference gives zeros.
    """
    L = graph.edge_len
    tp = weighted_lcs(list(pred), list(gt), [L[e] for e in gt])
    return _prf(
        tp,
        float(sum(L[e] for e in pred)),
        float(sum(L[e] for e in gt)),
    )
