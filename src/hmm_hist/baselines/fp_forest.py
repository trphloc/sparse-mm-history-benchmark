"""FP-forest of FP-Matching (Huang et al., IEEE MDM 2018), two implementations.

``FpForest`` is the explicit structure of the paper (Algorithms 1-5): one FP-tree per root
segment, every historical route inserted together with all its suffixes, one counter per
node, a per-tree dictionary SID -> nodes. It is the *reference*: a route of k edges creates
up to k(k+1)/2 nodes, so it is only usable on small histories and in tests.

``FpIndex`` answers the same two questions from the inverted index of a ``HistoryIndex``
(edge -> (trip, position)) without building any tree. The equivalence follows from
Algorithm 1: the tree rooted at ``a`` holds one inserted suffix per occurrence of ``a``, and
on that suffix every later position j adds 1 to exactly one node labelled ``s_j``. Hence

* ``GetFreq(a, b)`` (Alg. 4) = number of position pairs i < j inside one historical route
  with ``s_i == a`` and ``s_j == b``, summed over routes (per occurrence, any distance);
* a node's counter = number of occurrences of its root-to-node path as a contiguous
  sub-route, so ``ComplementRoute(a, b)`` (Alg. 5) = the most frequent contiguous
  sub-route that starts with ``a`` and ends with ``b``.

Both classes expose ``get_freq`` (paper, raw), ``freq`` (with project choice P2) and
``best_path`` (with project choice P3). Project choices where the paper is silent:

* P2  ``freq(s, s)`` = counter of the root of tree ``s`` (number of times history passes
      ``s``). Raw ``GetFreq(s, s)`` only counts loops, which would give two consecutive GPS
      points on one segment a zero weight.
* P3  ties between equally frequent paths: fewer metres first, then the smaller edge-id
      tuple (the paper keeps whichever node comes last in the dictionary list).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..history import HistoryIndex


# --------------------------------------------------------------------- explicit reference
@dataclass(eq=False)
class FpNode:
    sid: int
    counter: int = 0
    parent: FpNode | None = None
    children: dict[int, FpNode] = field(default_factory=dict)


@dataclass(eq=False)
class FpTree:
    root: FpNode
    index: dict[int, list[FpNode]] = field(default_factory=dict)  # SID -> non-root nodes


def _pick(cands: list[tuple[int, tuple[int, ...]]], edge_len) -> tuple[int, ...] | None:
    """Most frequent path; ties (P3): fewer metres, then the smaller edge tuple."""
    if not cands:
        return None
    top = max(c for c, _ in cands)
    tied = [p for c, p in cands if c == top]
    return min(tied, key=lambda p: (float(sum(edge_len[e] for e in p)), p))


class FpForest:
    """Explicit FP-forest, built exactly as Algorithm 1 (CreateForest)."""

    def __init__(self, routes, edge_len=None):
        self.trees: dict[int, FpTree] = {}
        self.n_insertions = 0
        self.edge_len = edge_len
        for route in routes:
            seq = [int(e) for e in route]
            for start in range(len(seq)):  # the route itself and its k-1 suffixes
                self._insert(seq[start:])

    def _insert(self, seq: list[int]) -> None:
        self.n_insertions += 1
        tree = self.trees.get(seq[0])  # FindTree
        if tree is None:
            tree = self.trees[seq[0]] = FpTree(FpNode(seq[0]))
        tree.root.counter += 1
        cur = tree.root
        for s in seq[1:]:
            n = cur.children.get(s)  # FindChild
            if n is None:
                n = FpNode(s, parent=cur)
                cur.children[s] = n
                tree.index.setdefault(s, []).append(n)
            n.counter += 1
            cur = n

    @property
    def n_nodes(self) -> int:
        return sum(1 + sum(len(v) for v in t.index.values()) for t in self.trees.values())

    def get_freq(self, sid: int, eid: int) -> int:
        """Algorithm 4, as printed: sum of the counters of the ``eid`` nodes of tree ``sid``."""
        tree = self.trees.get(sid)
        if tree is None:
            return 0
        return sum(n.counter for n in tree.index.get(eid, []))

    def freq(self, a: int, b: int) -> int:
        if a == b:  # P2
            tree = self.trees.get(a)
            return tree.root.counter if tree is not None else 0
        return self.get_freq(a, b)

    def paths(self, sid: int, eid: int) -> list[tuple[int, tuple[int, ...]]]:
        """(counter, root-to-node path) for every ``eid`` node of tree ``sid``."""
        tree = self.trees.get(sid)
        out = []
        for n in tree.index.get(eid, []) if tree is not None else []:
            p, cur = [], n
            while cur is not None:
                p.append(cur.sid)
                cur = cur.parent
            out.append((n.counter, tuple(reversed(p))))
        return out

    def best_path(self, a: int, b: int) -> tuple[int, ...] | None:
        """Algorithm 5 (ComplementRoute) with tie rule P3; None if no historical path."""
        if self.edge_len is None:
            raise ValueError("best_path needs edge_len for the tie rule")
        return _pick(self.paths(a, b), self.edge_len)


# --------------------------------------------------------------------- scalable equivalent
class FpIndex:
    """Same answers as ``FpForest`` from the arrays of a ``HistoryIndex`` (no tree).

    Uses only the route storage and inverted index of ``hist``; its EFM+ semantics
    (``dmax``, per-trip counting, nearest pair) are *not* applied here.
    """

    def __init__(self, hist: HistoryIndex, cache_limit: int = 200_000):
        self.h = hist
        self.edge_len = hist.g.edge_len
        self.cache_limit = cache_limit
        self._freq: dict[tuple[int, int], int] = {}
        self._path: dict[tuple[int, int], tuple[int, ...] | None] = {}

    def clear(self) -> None:
        self._freq.clear()
        self._path.clear()

    def _gidx(self, e: int) -> np.ndarray:
        """Positions of edge ``e`` in the concatenated route array, ascending."""
        h = self.h
        if e < 0 or e >= len(h.occ_ptr) - 1:
            return np.zeros(0, dtype=np.int64)
        lo, hi = h.occ_ptr[e], h.occ_ptr[e + 1]
        return h.trip_ptr[h.occ_trip[lo:hi]] + h.occ_pos[lo:hi]

    def occurrences(self, e: int) -> int:
        return len(self._gidx(e))

    def get_freq(self, a: int, b: int) -> int:
        """Pairs i < j in one route with s_i = a, s_j = b (= Algorithm 4 on the forest)."""
        ga, gb = self._gidx(a), self._gidx(b)
        if not len(ga) or not len(gb):
            return 0
        h = self.h
        start = h.trip_ptr[np.searchsorted(h.trip_ptr, gb, "right") - 1]  # route start of each b
        return int((np.searchsorted(ga, gb, "left") - np.searchsorted(ga, start, "left")).sum())

    def freq(self, a: int, b: int) -> int:
        key = (a, b)
        hit = self._freq.get(key)
        if hit is None:
            hit = self.occurrences(a) if a == b else self.get_freq(a, b)  # P2
            if len(self._freq) >= self.cache_limit:
                self._freq.clear()
            self._freq[key] = hit
        return hit

    def paths(self, a: int, b: int) -> list[tuple[int, tuple[int, ...]]]:
        ga, gb = self._gidx(a), self._gidx(b)
        if not len(ga) or not len(gb):
            return []
        h = self.h
        count: Counter = Counter()
        # for every occurrence of a: the b occurrences after it in the same route
        lo = np.searchsorted(gb, ga, "right")
        trip_a = np.searchsorted(h.trip_ptr, ga, "right") - 1
        hi = np.searchsorted(gb, h.trip_ptr[trip_a + 1], "left")
        edges = h.edges
        for i, x, y in zip(ga.tolist(), lo.tolist(), hi.tolist(), strict=True):
            for j in gb[x:y].tolist():
                count[edges[i : j + 1].tobytes()] += 1
        dt = edges.dtype
        return [(c, tuple(np.frombuffer(k, dtype=dt).tolist())) for k, c in count.items()]

    def best_path(self, a: int, b: int) -> tuple[int, ...] | None:
        key = (a, b)
        if key not in self._path:
            if len(self._path) >= self.cache_limit:
                self._path.clear()
            self._path[key] = _pick(self.paths(a, b), self.edge_len)
        return self._path[key]


def fp_index_for(hist: HistoryIndex) -> FpIndex:
    """One shared ``FpIndex`` per ``HistoryIndex`` (kept on the history object)."""
    fp = getattr(hist, "fp", None)
    if fp is None:
        fp = hist.fp = FpIndex(hist)
    return fp
