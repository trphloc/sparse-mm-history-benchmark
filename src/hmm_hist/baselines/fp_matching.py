"""FP-Matching online phase (Huang et al., IEEE MDM 2018, Section V), preset ``FP-M``.

1. Candidates: the k nearest segments within a radius (shared ``find_candidates``).
2. Edge weight between candidate ``a`` of point i and ``b`` of point i+1 (Eq. 1-3):

       W(c)        = Gaussian density of the GPS-to-segment distance (sigma, mu)
       Weight(a,b) = (1 + beta) W(a) W(b) / (beta W(a) + W(b))
       weight      = Weight(a, b) * Freq(a -> b)

3. Dynamic programming (Alg. 6): the candidate sequence with the largest *sum* of weights.
4. Complement (Alg. 5): two chosen segments that are not directly connected are joined by
   the most frequent historical path between them, else by the shortest path.

Project choices where the paper is silent (P2/P3 live in ``fp_forest``):

* P1  ties in the DP (e.g. a whole step with Freq = 0): larger sum of W along the path,
      then the smaller edge id. Deterministic, adds no history.
* P4  no historical path and no shortest path within the shared connector limit
      (``route_factor * gap + route_extra``, the limit every method in this repo uses):
      the route is cut there and a new connected segment starts.
* P5  mu = 0.

Two consecutive points on the same segment keep that segment (no complement); two
segments where the second directly follows the first are already connected.
"""

from __future__ import annotations

import math

import numpy as np

from ..candidates import Candidate, find_candidates
from ..connectors import Connector
from ..graph import RoadGraph
from ..routing import Router, route_length


def gauss_w(dist: float, sigma: float, mu: float = 0.0) -> float:
    """Eq. 1."""
    return math.exp(-((dist - mu) ** 2) / (2.0 * sigma * sigma)) / (math.sqrt(2 * math.pi) * sigma)


def pair_weight(wa: float, wb: float, beta: float) -> float:
    """Eq. 2: (1 + beta) Wa Wb / (beta Wa + Wb)."""
    den = beta * wa + wb
    return (1.0 + beta) * wa * wb / den if den > 0.0 else 0.0


def edge_weight(wa: float, wb: float, beta: float, freq: float) -> float:
    """Eq. 3."""
    return pair_weight(wa, wb, beta) * freq


def find_best_path(layers: list[list[tuple[int, float]]], freq, beta: float) -> list[int]:
    """Algorithm 6 with tie rule P1.

    ``layers[t]`` lists (segment id, W) of the candidates of point t; ``freq(a, b)`` is the
    frequency lookup. Returns the chosen candidate index per layer, maximising
    (sum of edge weights, sum of W, then smaller segment ids from the last point back).
    """
    if not layers:
        return []
    f = [(0.0, w) for _, w in layers[0]]
    back: list[list[int]] = []
    for t in range(1, len(layers)):
        prev, cur = layers[t - 1], layers[t]
        nf, nb = [], []
        for sb, wb in cur:
            best, arg = None, -1
            for i, (sa, wa) in enumerate(prev):
                key = (f[i][0] + edge_weight(wa, wb, beta, freq(sa, sb)), f[i][1] + wb, -sa)
                if best is None or key > best:
                    best, arg = key, i
            nf.append(best[:2])
            nb.append(arg)
        f = nf
        back.append(nb)
    last = layers[-1]
    j = max(range(len(last)), key=lambda i: (f[i][0], f[i][1], -last[i][0]))
    out = [j]
    for nb in reversed(back):
        j = nb[j]
        out.append(j)
    return out[::-1]


def path_score(layers, choice, freq, beta: float) -> tuple[float, float]:
    """Objective of one candidate sequence: (sum of edge weights, sum of W). For tests."""
    s = sum(
        edge_weight(
            layers[t][choice[t]][1],
            layers[t + 1][choice[t + 1]][1],
            beta,
            freq(layers[t][choice[t]][0], layers[t + 1][choice[t + 1]][0]),
        )
        for t in range(len(layers) - 1)
    )
    return s, sum(layers[t][choice[t]][1] for t in range(len(layers)))


class FpMatcher:
    """FP-Matching on the shared graph / candidates / history; returns ``MatchResult``."""

    def __init__(self, graph: RoadGraph, cfg, fp, router: Router | None = None):
        self.g = graph
        self.cfg = cfg
        self.fp = fp  # FpIndex or FpForest
        self.router = router or Router(graph)

    def limit(self, gc: float) -> float:
        return gc * self.cfg.route_factor + self.cfg.route_extra

    def complement(self, a: Candidate, b: Candidate, limit: float) -> Connector | None:
        """The route FP-Matching uses between two chosen candidates (None: cannot connect)."""
        g = self.g
        if a.edge == b.edge:
            return Connector((a.edge,), max(0.0, b.offset - a.offset), {"same"})
        if g.follows(a.edge, b.edge):
            edges, src = (a.edge, b.edge), "adj"
        else:
            edges, src = self.fp.best_path(a.edge, b.edge), "fp"
            if edges is not None and not g.is_contiguous(edges):
                edges = None  # cannot happen with contiguous history pieces; stay safe
            if edges is None:
                edges, src = self.router.shortest(a, b, limit, self.cfg.conn.backward_tol), "sp"
                if edges is None:
                    return None
        return Connector(tuple(edges), route_length(g, tuple(edges), a, b), {src})

    def match(self, xy: np.ndarray):
        from ..matcher import Gap, MatchResult

        cfg = self.cfg
        xy = np.asarray(xy, dtype=float)
        T = len(xy)
        cands = [find_candidates(self.g, x, y, cfg.radius, cfg.max_cands) for x, y in xy]
        valid = [t for t in range(T) if cands[t]]
        layers = [
            [(c.edge, gauss_w(c.dist, cfg.score.sigma, cfg.fp_mu)) for c in cands[t]] for t in valid
        ]
        choice = find_best_path(layers, self.fp.freq, cfg.fp_beta)
        point_edge: list[int | None] = [None] * T
        point_pos: list[int | None] = [None] * T
        route: list[int] = []
        seg_starts: list[int] = []
        gaps: list[Gap] = []
        prev_t, prev_c = None, None
        for t, j in zip(valid, choice, strict=True):
            b = cands[t][j]
            point_edge[t] = b.edge
            conn = None
            if prev_c is not None:
                gc = float(np.linalg.norm(xy[t] - xy[prev_t]))
                conn = self.complement(prev_c, b, self.limit(gc))
            if conn is None:  # first point, or P4: cut the route here
                seg_starts.append(len(route))
                route.append(b.edge)
            else:
                route.extend(conn.edges[1:])
                gaps.append(Gap(prev_t, t, conn, self.fp.freq(prev_c.edge, b.edge)))
            point_pos[t] = len(route) - 1
            prev_t, prev_c = t, b
        return MatchResult(
            route=route,
            point_edge=point_edge,
            point_pos=point_pos,
            seg_starts=seg_starts,
            gaps=gaps,
            n_segments=len(seg_starts),
            n_no_candidate=T - len(valid),
            connector_counts=[1] * len(gaps),
            cands=cands,
        )
