"""History counts n(a,u,b), N(a,b) and route witnesses, computed exactly on demand.

Semantics (plan §5.1, locked here and covered by tests):

* History is a list of trips, each a contiguous sequence of edge ids.
* For an ordered edge pair (a, b), a trip *supports* (a, b) if it has an occurrence of a at
  position i and of b at a later position j > i such that the length of the edges strictly
  between them (positions i+1..j-1) is at most ``dmax`` metres. If several occurrence pairs
  qualify, the one with the shortest inner length is used (ties: earliest i).
* ``N(a, b)``     = number of supporting trips (each trip counted once).
* ``n(a, u, b)``  = number of supporting trips whose chosen inner segment contains u
                    (once per trip even if u repeats).
* ``routes[(a,b)]`` = Counter of the exact inner sequences (route witnesses).

Within the ``dmax`` domain the counts are exact; outside it the pair has N = 0. Instead of
materialising the (huge) table, the index stores every trip once plus an inverted index
edge -> (trip, position) as flat numpy arrays and answers queries lazily with a cache.
A materialised table for scale is a later, separate step (track P) that must reproduce
these numbers.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .graph import RoadGraph


@dataclass
class PairStats:
    N: int = 0
    edge_counts: Counter = field(default_factory=Counter)  # u -> n(a,u,b)
    routes: Counter = field(default_factory=Counter)  # inner tuple -> #trips

    def ratio(self, u: int) -> float:
        return self.edge_counts.get(u, 0) / self.N if self.N else 0.0


EMPTY = PairStats()


class HistoryIndex:
    """Exact on-demand counts over a compact numpy inverted index.

    Memory: the concatenated edge sequence plus (trip, position) per occurrence, all
    int32/int64 arrays, so large histories can be shared copy-on-write by forked workers.
    """

    def __init__(
        self, graph: RoadGraph, trips, dmax: float, cache_limit: int = 100_000, times=None
    ):
        """``times`` (optional, HTMM baseline only): for each trip, the travel time (s) on
        each of its edges; kept as ``ttime``, aligned with ``edges``."""
        self.g = graph
        self.dmax = float(dmax)
        trips = list(trips)
        seqs = [np.asarray(t, dtype=np.int32) for t in trips if len(t)]
        lens = np.array([len(x) for x in seqs], dtype=np.int64)
        self.trip_ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.edges = np.concatenate(seqs) if seqs else np.zeros(0, dtype=np.int32)
        trip_of = np.repeat(np.arange(len(seqs), dtype=np.int32), lens)
        order = np.argsort(self.edges, kind="stable")
        self.occ_trip = trip_of[order]
        self.occ_pos = (order - self.trip_ptr[trip_of[order]]).astype(np.int32)
        counts = np.bincount(self.edges, minlength=graph.n_edges) if len(self.edges) else None
        self.occ_ptr = np.zeros(graph.n_edges + 1, dtype=np.int64)
        if counts is not None:
            self.occ_ptr[1:] = np.cumsum(counts)
        # Cumulative edge length along the concatenated sequence: the inner length of an
        # occurrence pair (gi, gj) is cum[gj] - cum[gi + 1]. Differences can be off from the
        # direct sum by a few ulps of cum[-1]; decisions closer than ``self._tol`` to dmax,
        # and every choice between several occurrences of one trip, use the direct sum.
        lens_seq = graph.edge_len[self.edges] if len(self.edges) else np.zeros(0)
        self.cum = np.concatenate([[0.0], np.cumsum(lens_seq, dtype=np.float64)])
        self._tol = max(1e-6, 1e-9 * float(self.cum[-1]))
        self._cache: dict[tuple[int, int], PairStats] = {}
        # Query results are cached per process; the cache is emptied when it holds more than
        # ``cache_limit`` pairs (a safety cap; one pair on the full ~178k-trip history takes
        # ~165 KB). The runner also clears it before every job. The cap must stay above the
        # pairs one job needs (up to ~16k), otherwise it is emptied mid-job and every config
        # re-queries. Results do not depend on the cache.
        self.cache_limit = cache_limit
        self.fp = None  # FpIndex of the FP-Matching baseline, created on first use
        self.hp = None  # HpIndex of the HTMM baseline, created on first use
        # HTMM: travel time per position of ``edges`` (float32), given here or loaded on
        # first use by ``ttime_loader`` (set by realdata.load_history when the sidecar exists)
        self.ttime: np.ndarray | None = None
        self.ttime_loader = None
        if times is not None:
            pairs = zip(times, trips, strict=True)
            tt = [np.asarray(x, dtype=np.float32) for x, t in pairs if len(t)]
            if [len(x) for x in tt] != lens.tolist():
                raise ValueError("times must give one travel time per edge of every trip")
            self.ttime = np.concatenate(tt) if tt else np.zeros(0, dtype=np.float32)

    @property
    def n_trips(self) -> int:
        return len(self.trip_ptr) - 1

    def load_times(self) -> None:
        """Load the per-edge travel times if they were not given and a loader is set."""
        if self.ttime is None and self.ttime_loader is not None:
            tt = np.asarray(self.ttime_loader(), dtype=np.float32)
            if len(tt) != len(self.edges):
                raise ValueError("history travel times do not align with the history routes")
            self.ttime = tt

    def trip(self, k: int) -> np.ndarray:
        return self.edges[self.trip_ptr[k] : self.trip_ptr[k + 1]]

    def _occ(self, e: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.occ_ptr[e], self.occ_ptr[e + 1]
        return self.occ_trip[lo:hi], self.occ_pos[lo:hi]

    def edge_trip_count(self, e: int) -> int:
        return len(np.unique(self._occ(e)[0]))

    def query(self, a: int, b: int) -> PairStats:
        if a == b or a >= len(self.occ_ptr) - 1 or b >= len(self.occ_ptr) - 1:
            return EMPTY
        key = (a, b)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        st = self._compute(a, b)
        if len(self._cache) >= self.cache_limit:
            self._cache.clear()
        self._cache[key] = st
        return st

    def _compute(self, a: int, b: int) -> PairStats:
        """Same result as ``_query_loop``, vectorised over all trips that contain a.

        Occurrences are addressed by their global position g in ``self.edges``; within one
        edge they are sorted by g, i.e. by (trip, position). For every occurrence of a the
        first later occurrence of b in the same trip is found with one searchsorted.
        """
        ta, pa = self._occ(a)
        tb, pb = self._occ(b)
        if not len(ta) or not len(tb):
            return EMPTY
        ga = self.trip_ptr[ta] + pa
        gb = self.trip_ptr[tb] + pb
        k = np.searchsorted(gb, ga, "right")  # first b occurrence after each a occurrence
        ok = k < len(gb)
        k = k[ok]
        gi, ti = ga[ok], ta[ok]
        same = tb[k] == ti
        gi, gj, ti = gi[same], gb[k][same], ti[same]
        if not len(gi):
            return EMPTY
        lens = self.cum[gj] - self.cum[gi + 1]
        # Where the cumulative difference could decide differently from the direct sum used
        # by _query_loop, recompute those lengths exactly as it did: (1) lengths within
        # _tol of dmax, then (2) among the remaining candidates of one trip, those within
        # _tol of the trip's minimum when there are at least two of them (near ties).
        tol = self._tol
        L = self.g.edge_len
        edges = self.edges

        def exact(rows: np.ndarray) -> None:
            for q in rows.tolist():
                lens[q] = float(L[edges[gi[q] + 1 : gj[q]]].sum())

        exact(np.flatnonzero(np.abs(lens - self.dmax) <= tol))
        keep = np.flatnonzero(lens <= self.dmax)
        if not len(keep):
            return EMPTY
        tk = ti[keep]
        if len(keep) > 1 and (tk[1:] == tk[:-1]).any():
            starts = np.flatnonzero(np.r_[True, tk[1:] != tk[:-1]])
            tmin = np.minimum.reduceat(lens[keep], starts)
            grp = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(keep)]))
            near = lens[keep] - tmin[grp] <= tol
            n_near = np.bincount(grp, weights=near)
            exact(keep[near & (n_near[grp] >= 2)])
        # per trip: shortest inner length, ties -> earliest occurrence of a
        o = keep[np.lexsort((gi[keep], lens[keep], ti[keep]))]
        first = np.ones(len(o), dtype=bool)
        first[1:] = ti[o][1:] != ti[o][:-1]
        sel = o[first]  # one per supporting trip, in trip order
        s0, n_in = gi[sel] + 1, gj[sel] - gi[sel] - 1
        st = PairStats(N=len(sel))
        rep, counts, ok = self._group_routes(s0, n_in)
        if not ok:  # hash collision (never seen): exact grouping
            rep, counts = self._group_routes_exact(s0, n_in)
        for r, c in zip(rep.tolist(), counts.tolist(), strict=True):
            st.routes[tuple(self.edges[s0[r] : s0[r] + n_in[r]].tolist())] = c
        # n(a, u, b): each distinct route adds its count once per distinct inner edge
        m = n_in[rep]
        if m.sum():
            flat = self.edges[
                np.repeat(s0[rep] - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(m.sum())
            ]
            rid = np.repeat(np.arange(len(rep)), m)
            key = np.unique(rid.astype(np.int64) * self.g.n_edges + flat)
            u, inv = np.unique(key % self.g.n_edges, return_inverse=True)
            tot = np.bincount(inv, weights=counts[key // self.g.n_edges]).astype(np.int64)
            st.edge_counts.update(dict(zip(u.tolist(), tot.tolist(), strict=True)))
        return st

    def _group_routes(self, s0: np.ndarray, n_in: np.ndarray):
        """Group the chosen inner segments (start s0, length n_in; one per supporting trip,
        in trip order) into distinct routes. Returns (first member of each route, in order of
        first appearance; member count; ok). Grouping is by a 64-bit position-weighted hash
        and is then verified element by element; ok is False if two different routes shared
        a hash."""
        n = len(s0)
        h = np.zeros(n, dtype=np.uint64)
        tot = int(n_in.sum())
        if tot:
            off = np.r_[0, np.cumsum(n_in)[:-1]]
            k = np.arange(tot) - np.repeat(off, n_in)  # position inside the route
            flat = self.edges[np.repeat(s0, n_in) + k].astype(np.uint64) + np.uint64(1)
            prod = flat * self._weights(int(n_in.max()))[k]
            nz = np.flatnonzero(n_in)
            h[nz] = np.add.reduceat(prod, off[nz])
        h ^= n_in.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        _, first, inv, counts = np.unique(
            h, return_index=True, return_inverse=True, return_counts=True
        )
        rep_of = first[inv]  # first member with the same hash
        if (n_in[rep_of] != n_in).any():
            return first, counts, False
        if tot:
            same = flat == self.edges[np.repeat(s0[rep_of], n_in) + k].astype(np.uint64) + 1
            if not same.all():
                return first, counts, False
        order = np.argsort(first, kind="stable")
        return first[order], counts[order], True

    def _group_routes_exact(self, s0: np.ndarray, n_in: np.ndarray):
        seen: dict[tuple, int] = {}
        reps, counts = [], []
        for q in range(len(s0)):
            t = tuple(self.edges[s0[q] : s0[q] + n_in[q]].tolist())
            if t in seen:
                counts[seen[t]] += 1
            else:
                seen[t] = len(reps)
                reps.append(q)
                counts.append(1)
        return np.array(reps, dtype=np.int64), np.array(counts, dtype=np.int64)

    def _weights(self, m: int) -> np.ndarray:
        """Fixed random odd 64-bit weights per position (seed 0), grown on demand."""
        w = getattr(self, "_w", None)
        if w is None or len(w) < m:
            rng = np.random.default_rng(0)
            w = rng.integers(0, 2**63, size=max(m, 1024), dtype=np.uint64) * np.uint64(2) + 1
            self._w = w
        return w

    def _query_loop(self, a: int, b: int) -> PairStats:
        """Previous per-trip Python loop (no cache); kept as a reference for tests."""
        if a == b or a >= len(self.occ_ptr) - 1 or b >= len(self.occ_ptr) - 1:
            return EMPTY
        ta, pa = self._occ(a)
        tb, pb = self._occ(b)
        st = PairStats()
        if len(ta) and len(tb):
            L = self.g.edge_len
            for tid in np.intersect1d(ta, tb):
                ia = pa[np.searchsorted(ta, tid) : np.searchsorted(ta, tid, "right")]
                jb = pb[np.searchsorted(tb, tid) : np.searchsorted(tb, tid, "right")]
                seq = self.trip(int(tid))
                best = None  # (inner_len, i, j)
                for i in ia.tolist():
                    k = int(np.searchsorted(jb, i, "right"))  # first j > i
                    if k == len(jb):
                        continue
                    j = int(jb[k])
                    inner_len = float(L[seq[i + 1 : j]].sum())
                    if inner_len <= self.dmax and (best is None or inner_len < best[0]):
                        best = (inner_len, i, j)
                if best is None:
                    continue
                _, i, j = best
                inner = tuple(seq[i + 1 : j].tolist())
                st.N += 1
                st.routes[inner] += 1
                for u in set(inner):
                    st.edge_counts[u] += 1
        return st if st.N else EMPTY


def brute_force_stats(graph: RoadGraph, trips: list, dmax: float, a: int, b: int) -> PairStats:
    """Slow reference used only in tests: same semantics, written as directly as possible."""
    st = PairStats()
    if a == b:
        return st
    for edges in trips:
        edges = list(edges)
        cands = []
        for i, ei in enumerate(edges):
            if ei != a:
                continue
            for j in range(i + 1, len(edges)):
                if edges[j] == b:
                    inner = edges[i + 1 : j]
                    L = float(sum(graph.edge_len[u] for u in inner))
                    if L <= dmax:
                        cands.append((L, i, j))
                    break
        if not cands:
            continue
        _, i, j = min(cands)
        inner = tuple(edges[i + 1 : j])
        st.N += 1
        st.routes[inner] += 1
        for u in set(inner):
            st.edge_counts[u] += 1
    return st
