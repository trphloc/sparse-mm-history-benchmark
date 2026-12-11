"""HTMM (Li, Zhang, Gao, Sensors 22(8):3057, 2022, DOI 10.3390/s22083057), preset ``HTMM``.

Re-implemented from the paper (no public code found). Three parts:

1. Historical path index (Section 3.4.3). The HP-forest holds every historical route and
   all its suffixes; a node of the tree rooted at ``a`` is one contiguous sub-route starting
   with ``a``, with ``cnt`` (times passed) and ``stime`` (travel times on the node's
   segment). ``HpIndex`` returns the same information from the arrays of a ``HistoryIndex``
   without building trees (same equivalence as ``FpIndex`` in ``fp_forest.py``):
   for a segment pair (a, b), every distinct contiguous sub-route a ... b, its number of
   occurrences, and the mean travel time on each of its segments over those occurrences.

2. Local candidate path selection (Section 3.5). Between two candidate points: the
   historical paths between their segments; none -> the shortest path; one -> that path;
   several -> the one with the largest ``S_k = w_time * S_time_k + w_fre * F_k`` (Eq. 3-7).

3. Matched point search (Section 3.6.1). Observation probability = Gaussian of the GPS
   distance times an exponential of the heading difference (Eq. 8); transition probability
   = cosine similarity between the historical speeds of the path's segments and the average
   speed of the trip on it (Eq. 9-11); Viterbi over the product. The lattice / Viterbi code
   is the one in ``matcher.py`` (shared with the other presets).

Readings and project choices where the paper is silent or inconsistent are numbered
H1 ... H10 and marked in the code below.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..candidates import Candidate
from ..connectors import Connector
from ..graph import RoadGraph
from ..history import HistoryIndex
from ..routing import Router, route_length

TIME_SIMS = ("paper", "abs")


@dataclass
class PairPaths:
    """All distinct historical paths a ... b (contiguous sub-routes) of one segment pair.

    Arrays are per distinct path: ``start`` / ``n`` address one occurrence in the
    concatenated history (edges[start : start + n]); ``count`` = occurrences (c_s^k);
    ``t_first`` / ``t_inner`` / ``t_last`` = mean travel time on the first segment, summed
    over the intermediate segments, and on the last segment; ``metres`` = full length.
    ``mean_t`` holds the per-segment means of all paths back to back (``ptr`` delimits).
    """

    start: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    n: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    count: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    t_first: np.ndarray = field(default_factory=lambda: np.zeros(0))
    t_inner: np.ndarray = field(default_factory=lambda: np.zeros(0))
    t_last: np.ndarray = field(default_factory=lambda: np.zeros(0))
    metres: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mean_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ptr: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.start)

    @property
    def total(self) -> int:
        """Sum of c_s^k over the paths: the denominator of Eq. 6."""
        return int(self.count.sum())

    def times(self, k: int) -> np.ndarray:
        return self.mean_t[self.ptr[k] : self.ptr[k + 1]]


NO_PATHS = PairPaths()


class HpIndex:
    """Historical path index: the HP-forest queries of HTMM answered from ``HistoryIndex``.

    Needs ``hist.ttime``: the travel time of every position of the concatenated history
    routes (meta paths, ``htmm_times.py``). The EFM+ semantics of ``HistoryIndex`` (dmax,
    per-trip counting, nearest pair) are *not* used.
    """

    def __init__(self, hist: HistoryIndex, cache_limit: int = 100_000):
        if hist.ttime is None:
            raise ValueError(
                "HTMM needs the travel time of every history segment (meta paths): build "
                "the .ttime.parquet sidecar with scripts/build_history_times.py"
            )
        if len(hist.ttime) != len(hist.edges):
            raise ValueError("history travel times do not align with the history routes")
        self.h = hist
        self.tt = np.nan_to_num(np.asarray(hist.ttime, dtype=np.float64), nan=0.0)
        self.cache_limit = cache_limit
        self._cache: dict[tuple[int, int], PairPaths] = {}

    def clear(self) -> None:
        self._cache.clear()

    def _gidx(self, e: int) -> np.ndarray:
        h = self.h
        if e < 0 or e >= len(h.occ_ptr) - 1:
            return np.zeros(0, dtype=np.int64)
        lo, hi = h.occ_ptr[e], h.occ_ptr[e + 1]
        return h.trip_ptr[h.occ_trip[lo:hi]] + h.occ_pos[lo:hi]

    def paths(self, a: int, b: int) -> PairPaths:
        key = (a, b)
        hit = self._cache.get(key)
        if hit is None:
            hit = self._compute(a, b)
            if len(self._cache) >= self.cache_limit:
                self._cache.clear()
            self._cache[key] = hit
        return hit

    def _compute(self, a: int, b: int) -> PairPaths:
        ga, gb = self._gidx(a), self._gidx(b)
        if not len(ga) or not len(gb):
            return NO_PATHS
        h = self.h
        # for every occurrence of a: all occurrences of b after it in the same route
        trip_a = np.searchsorted(h.trip_ptr, ga, "right") - 1
        lo = np.searchsorted(gb, ga, "right")
        hi = np.searchsorted(gb, h.trip_ptr[trip_a + 1], "left")
        cnt = np.maximum(hi - lo, 0)
        tot = int(cnt.sum())
        if tot == 0:
            return NO_PATHS
        s0 = np.repeat(ga, cnt)
        gj = gb[np.repeat(lo - (np.cumsum(cnt) - cnt), cnt) + np.arange(tot)]
        n = gj - s0 + 1
        rep, inv, counts, flat, k = self._group(s0, n)
        # mean travel time per segment of each distinct path, over its occurrences (Eq. 3)
        m = n[rep]
        ptr = np.concatenate([[0], np.cumsum(m)]).astype(np.int64)
        target = np.repeat(ptr[:-1][inv], n) + k
        mean_t = np.bincount(target, weights=self.tt[flat], minlength=int(ptr[-1]))
        mean_t /= np.repeat(counts, m)
        first, last = mean_t[ptr[:-1]], mean_t[ptr[1:] - 1]
        inner = np.add.reduceat(mean_t, ptr[:-1]) - first - last
        metres = h.cum[s0[rep] + m] - h.cum[s0[rep]]
        inner = np.maximum(inner, 0.0)
        return PairPaths(s0[rep], m, counts, first, inner, last, metres, mean_t, ptr)

    def _group(self, s0: np.ndarray, n: np.ndarray):
        """Group occurrences (start s0, length n) into distinct edge sequences.

        Returns (index of the first occurrence of each distinct path, group of every
        occurrence, occurrences per group, positions of all elements in the history, their
        position inside their occurrence). Grouping is by a 64-bit position-weighted hash,
        verified element by element; on a collision it falls back to exact grouping.
        """
        h = self.h
        tot = int(n.sum())
        off = np.concatenate([[0], np.cumsum(n)[:-1]])
        k = np.arange(tot) - np.repeat(off, n)
        flat = np.repeat(s0, n) + k
        val = h.edges[flat].astype(np.uint64) + np.uint64(1)
        hsh = np.add.reduceat(val * h._weights(int(n.max()))[k], off)
        hsh ^= n.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        _, first, inv, counts = np.unique(
            hsh, return_index=True, return_inverse=True, return_counts=True
        )
        rep_of = first[inv]
        same = n[rep_of] == n
        if same.all():
            other = h.edges[np.repeat(s0[rep_of], n) + k].astype(np.uint64) + np.uint64(1)
            same = val == other
        if not same.all():  # hash collision (never seen): exact grouping
            seen: dict[bytes, int] = {}
            first_l, inv_l = [], []
            for q in range(len(s0)):
                key = h.edges[s0[q] : s0[q] + n[q]].tobytes()
                g = seen.setdefault(key, len(first_l))
                if g == len(first_l):
                    first_l.append(q)
                inv_l.append(g)
            first, inv = np.array(first_l), np.array(inv_l)
            counts = np.bincount(inv)
        return first, inv, counts.astype(np.int64), flat, k


def hp_index_for(hist: HistoryIndex) -> HpIndex:
    """One shared ``HpIndex`` per ``HistoryIndex`` (kept on the history object)."""
    hp = getattr(hist, "hp", None)
    if hp is None:
        hist.load_times()
        hp = hist.hp = HpIndex(hist)
    return hp


# ------------------------------------------------------------------ Section 3.5: Eq. 3-7
def estimated_time(pp: PairPaths, fa: float, fb: float) -> np.ndarray:
    """Estimated travel time of every path between the two candidate points (Eq. 3-4).

    Intermediate segments: mean historical travel time (Eq. 3). First / last segment: the
    mean travel time scaled by the share of the segment that lies between the candidate
    point and the segment end (``fa``) / start (``fb``) — reading H2 of Eq. 4.
    """
    return pp.t_first * fa + pp.t_inner + pp.t_last * fb


def time_similarity(dt: float | None, est: np.ndarray, mode: str = "paper") -> np.ndarray:
    """Eq. 5. ``paper``: (dt - est) / dt exactly as printed. ``abs``: 1 - |dt - est| / dt
    (reading H3, not the default). No usable time difference -> 0 for every path (H4)."""
    if dt is None or not math.isfinite(dt) or dt <= 0:
        return np.zeros(len(est))
    if mode == "abs":
        return 1.0 - np.abs(dt - est) / dt
    return (dt - est) / dt


def frequency(pp: PairPaths) -> np.ndarray:
    """Eq. 6: F_k = c_s^k / sum_k c_s^k."""
    return pp.count / pp.count.sum()


def path_scores(
    pp: PairPaths, fa: float, fb: float, dt: float | None, w_time: float, mode: str = "paper"
) -> np.ndarray:
    """Eq. 7 with w_fre = 1 - w_time (H5)."""
    s_time = time_similarity(dt, estimated_time(pp, fa, fb), mode)
    return w_time * s_time + (1.0 - w_time) * frequency(pp)


# ---------------------------------------------------------------- Section 3.6.1: Eq. 8-11
def heading_angle(xy: np.ndarray, t: int, edge_heading: float) -> float:
    """Angle (rad, 0..pi) between the driving direction at point t and a segment (Eq. 8).

    The data has no device heading, so the driving direction is the direction from the
    previous to the next point of the trajectory (H6); fewer than 5 m of movement -> 0.
    """
    lo, hi = max(t - 1, 0), min(t + 1, len(xy) - 1)
    d = xy[hi] - xy[lo]
    if math.hypot(d[0], d[1]) < 5.0:
        return 0.0
    gh = math.degrees(math.atan2(d[0], d[1])) % 360.0
    return math.radians(abs((edge_heading - gh + 180.0) % 360.0 - 180.0))


def observation_logp(dist: float, theta: float, sigma: float, lam: float) -> float:
    """Log of Eq. 8 without the terms shared by all candidates (1 / (sqrt(2 pi) sigma), lam).

    The distance enters squared: the paper says it "obeys the normal distribution" (the
    printed exponent lacks the square; H1). ``lam`` = 0 switches the heading term off.
    """
    return -(dist * dist) / (2.0 * sigma * sigma) - lam * theta


def transition_logp(lengths: np.ndarray, mean_t: np.ndarray, dt: float | None) -> float:
    """Log of Eq. 11: cosine similarity of the historical segment speeds v_j = length / t_j
    (Eq. 10) and the trip's average speed on the path (Eq. 9, the same for every segment).

    Segments without a positive historical travel time are left out; none left -> 1 (H8).
    The average speed cancels in the cosine; it is still computed as printed.
    """
    ok = mean_t > 0
    if not ok.any():
        return 0.0
    v = lengths[ok] / mean_t[ok]
    vbar = float(lengths.sum()) / dt if dt is not None and dt > 0 else 1.0
    num = float((v * vbar).sum())
    den = math.sqrt(float((v * v).sum())) * math.sqrt(len(v) * vbar * vbar)
    return math.log(num / den) if den > 0 and num > 0 else 0.0


class HtmmMatcher:
    """HTMM pieces used by ``Matcher``: observation score and the local candidate path."""

    def __init__(self, graph: RoadGraph, cfg, hp: HpIndex, router: Router | None = None):
        if cfg.htmm_time_sim not in TIME_SIMS:
            raise ValueError(f"htmm_time_sim must be one of {TIME_SIMS}")
        if not 0.0 <= cfg.htmm_w_time <= 1.0:
            raise ValueError("htmm_w_time must be in [0, 1]")
        self.g = graph
        self.cfg = cfg
        self.hp = hp
        self.router = router or Router(graph)

    def emissions(self, xy: np.ndarray, t: int, cands: list[Candidate]) -> np.ndarray:
        cfg = self.cfg
        lam = cfg.htmm_lam
        return np.array(
            [
                observation_logp(
                    c.dist,
                    heading_angle(xy, t, float(self.g.edge_heading[c.edge])) if lam > 0 else 0.0,
                    cfg.score.sigma,
                    lam,
                )
                for c in cands
            ]
        )

    def support(self, a: int, b: int) -> int:
        """Number of historical traversals a ... b (reported as ``Gap.N``)."""
        return self.hp.paths(a, b).total

    def _pick(self, pp: PairPaths, a: Candidate, b: Candidate, dt, limit: float) -> int | None:
        g, cfg = self.g, self.cfg
        la, lb = float(g.edge_len[a.edge]), float(g.edge_len[b.edge])
        fa = min(max((la - a.offset) / la, 0.0), 1.0)
        fb = min(max(b.offset / lb, 0.0), 1.0)
        s = path_scores(pp, fa, fb, dt, cfg.htmm_w_time, cfg.htmm_time_sim)
        if cfg.htmm_limit_hist:  # optional, off by default: the paper has no length limit
            s = np.where(pp.metres - a.offset - (lb - b.offset) <= limit, s, -np.inf)
            if not np.isfinite(s).any():
                return None
        top = np.flatnonzero(s == s.max())
        if len(top) == 1:
            return int(top[0])
        # H9 ties: more occurrences, then fewer metres, then the smaller edge tuple
        e = self.hp.h.edges
        return int(
            min(
                top.tolist(),
                key=lambda k: (
                    -int(pp.count[k]),
                    float(pp.metres[k]),
                    tuple(e[pp.start[k] : pp.start[k] + pp.n[k]].tolist()),
                ),
            )
        )

    def local_path(self, a: Candidate, b: Candidate, limit: float, dt: float | None):
        """The local candidate path between two candidate points (Section 3.5.1) with its
        transition score; None if the points cannot be connected."""
        g, cfg = self.g, self.cfg
        if a.edge == b.edge and b.offset >= a.offset - cfg.conn.backward_tol:
            # both points on one segment: the path is that segment (H10); Eq. 11 = 1
            return Connector((a.edge,), max(0.0, b.offset - a.offset), {"same"}, score=0.0)
        pp = self.hp.paths(a.edge, b.edge)
        edges: tuple[int, ...] | None = None
        k = None  # index of the chosen historical path in pp (its travel times feed Eq. 11)
        if g.follows(a.edge, b.edge):
            # adjacent segments: end of a = start of b, the path between them is empty (H10)
            edges, src = (a.edge, b.edge), "adj"
            two = np.flatnonzero(pp.n == 2)
            k = int(two[0]) if len(two) else None
        elif len(pp):
            k = self._pick(pp, a, b, dt, limit)
            if k is not None:
                s0 = int(pp.start[k])
                edges, src = tuple(self.hp.h.edges[s0 : s0 + int(pp.n[k])].tolist()), "hp"
        if edges is None:
            # no historical path: the shortest path, within the shared connector limit
            edges, src = self.router.shortest(a, b, limit, cfg.conn.backward_tol), "sp"
            if edges is None:
                return None
        score = 0.0
        if k is not None:
            score = transition_logp(g.edge_len[list(edges)], pp.times(k), dt)
        return Connector(edges, route_length(g, edges, a, b), {src}, score=score)
