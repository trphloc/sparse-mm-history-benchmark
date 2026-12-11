"""Lattice HMM matcher with connector backpointers (Viterbi), and named presets.

EFM+ = original Newson–Krumm HMM + history connectors + support-weighted history score.
All presets share candidates and the matcher code; they differ only by switches:

| preset | connectors              | history in score         |
|--------|-------------------------|--------------------------|
| T-SP   | shortest path           | none (original HMM)      |
| T-K    | k-shortest (k=3)        | none                     |
| L0     | sp + hist + efm         | none                     |
| L1     | sp + hist + efm         | hard select history conn |
| L2     | sp + hist + efm         | lambda fixed             |
| L2tau  | sp + hist + efm         | lambda fixed if N >= tau |
| L3     | sp + hist + efm         | lambda0 N/(N+alpha)      |
| Lalt   | sp + hist + efm         | lambda0 (1-exp(-N/alpha))|

Legacy baselines (re-implemented EFM paper pipeline, decoder="greedy"): GREEDY-SP assigns one
edge per point and fills gaps by shortest path (the paper's baseline); EFM-OLD fills gaps
with the EFM chain when N(a, b) >= min_support, else shortest path.

External history baseline (decoder="fp"): FP-M is FP-Matching (Huang et al., MDM 2018)
re-implemented in ``baselines/``; it shares candidates, graph, history routes and the
connector length limit, nothing else.

External history baseline (decoder="htmm"): HTMM (Li et al., Sensors 2022) re-implemented in
``baselines/htmm.py``. It runs on the lattice / Viterbi code below with its own observation
score, exactly one local path per candidate pair (chosen from the historical paths by travel
time and frequency) and its own transition score.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, fields

import numpy as np

from .baselines.fmm_ext import library_backend, match_pieces
from .baselines.fp_forest import fp_index_for
from .baselines.fp_matching import FpMatcher
from .baselines.htmm import HtmmMatcher, hp_index_for
from .candidates import Candidate, emission_logp, find_candidates
from .connectors import Connector, ConnectorConfig, build_connectors
from .graph import RoadGraph
from .history import EMPTY, HistoryIndex, PairStats
from .routing import Router
from .scoring import ScoreConfig, transition_score

HISTORY_SOURCES = {"hist", "efm"}


@dataclass
class MatcherConfig:
    name: str = "T-SP"
    radius: float = 50.0
    max_cands: int = 6
    route_factor: float = 2.0  # route length limit = factor * gap + extra
    route_extra: float = 300.0
    hard_select: bool = False
    # "viterbi" (lattice HMM), "greedy" (legacy EFM), "fp" (FP-M), "htmm" (HTMM),
    # "fmm" / "stmatch" (FMM library)
    decoder: str = "viterbi"
    htmm_w_time: float = 0.5  # HTMM Eq. 7: w_time; w_fre = 1 - w_time
    htmm_lam: float = 1.0  # HTMM Eq. 8: rate of the heading term (per radian); 0 = off
    htmm_time_sim: str = "paper"  # HTMM Eq. 5: "paper" (as printed) or "abs" (1 - |.|/dt)
    htmm_limit_hist: bool = False  # HTMM: also apply the connector length limit to history paths
    fp_beta: float = 1.0  # FP-M Eq. 2: relative weight of the two candidates of an edge
    fp_mu: float = 0.0  # FP-M Eq. 1: mean of the GPS-to-segment distance
    heading_tol: float = 30.0  # greedy: max |edge - GPS heading| (deg) to prefer an edge
    min_support: int = 1  # greedy: use the EFM chain only if N(a, b) >= min_support
    ext_gps_error: float = 50.0  # FMM/ST-M: GPS error (m) of the library emission
    ext_vmax: float = 30.0  # ST-M: max speed (m/s); path search bound factor * vmax * dt
    ext_factor: float = 1.5  # ST-M: factor of that bound
    # FMM/ST-M: library reverse_tolerance, share of an edge's length a match may move backward
    # along one edge (GPS noise on slow driving); 0 = library default, no backward move
    ext_reverse_tol: float = 0.0
    conn: ConnectorConfig = field(default_factory=ConnectorConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)

    @property
    def uses_history(self) -> bool:
        return (
            self.conn.history_routes > 0
            or self.conn.efm_chain
            or self.hard_select
            or self.score.lam_mode != "none"
            or self.decoder in ("fp", "htmm")
        )


def preset(name: str, **overrides) -> MatcherConfig:
    """Named configuration; ``overrides`` may set ScoreConfig or MatcherConfig fields."""
    hist_conn = ConnectorConfig(history_routes=2, efm_chain=True)
    if name in ("GREEDY-SP", "EFM-OLD"):  # legacy pipeline: 1 edge per point, no Viterbi
        conn = ConnectorConfig(efm_chain=name == "EFM-OLD")
        cfg = MatcherConfig(name=name, decoder="greedy", conn=conn)
        return _apply(cfg, overrides)
    if name == "FP-M":  # FP-Matching (MDM 2018); score.sigma is the sigma of Eq. 1
        return _apply(MatcherConfig(name=name, decoder="fp"), overrides)
    if name == "HTMM":  # HTMM (Sensors 2022); score.sigma is the sigma of Eq. 8
        return _apply(MatcherConfig(name=name, decoder="htmm"), overrides)
    if name == "FMM":  # FMM library, UBODT (baselines/fmm_ext.py); radius, max_cands = k
        return _apply(MatcherConfig(name=name, decoder="fmm", radius=100.0, max_cands=8), overrides)
    if name == "ST-M":  # FMM library STMATCH (spatial scores + speed bound, no temporal score)
        return _apply(
            MatcherConfig(name=name, decoder="stmatch", radius=100.0, max_cands=8), overrides
        )
    table = {
        "T-SP": (ConnectorConfig(), False, "none"),
        "T-K": (ConnectorConfig(k_shortest=3), False, "none"),
        "L0": (hist_conn, False, "none"),
        "L1": (hist_conn, True, "none"),
        "L2": (hist_conn, False, "fixed"),
        "L2tau": (hist_conn, False, "fixed_tau"),
        "L3": (hist_conn, False, "shrink"),
        "Lalt": (hist_conn, False, "alt"),
    }
    if name not in table:
        raise KeyError(f"unknown preset {name}; choose from {list(table)}")
    conn, hard, mode = table[name]
    cfg = MatcherConfig(
        name=name, hard_select=hard, conn=copy.deepcopy(conn), score=ScoreConfig(lam_mode=mode)
    )
    return _apply(cfg, overrides)


def _apply(cfg: MatcherConfig, overrides: dict) -> MatcherConfig:
    score_fields = {f.name for f in fields(ScoreConfig)}
    for k, v in overrides.items():
        if k in score_fields:
            setattr(cfg.score, k, v)
        elif hasattr(cfg, k) and k not in ("conn", "score", "name"):
            setattr(cfg, k, v)
        else:
            raise KeyError(f"unknown override {k}")
    cfg.score.__post_init__()  # re-validate modes
    return cfg


EXT_DECODERS = ("fmm", "stmatch")  # external library baselines (baselines/fmm_ext.py)

# Pseudo-GT and history routes are built with the original HMM but a looser connector limit:
# on dense GPS, real detours (one-way streets, U-turns around a block) exceed 2*gap + 300 m
# and break the lattice; +800 m removed ~2/3 of those breaks.
PGT_ROUTE_EXTRA = 800.0


def pgt_config(route_extra: float = PGT_ROUTE_EXTRA) -> MatcherConfig:
    """Matcher used to build pseudo-GT (dense reference) and history routes."""
    cfg = preset("T-SP")
    cfg.name = "PGT"
    cfg.route_extra = route_extra
    return cfg


def config_from_dict(d: dict) -> MatcherConfig:
    """Rebuild a MatcherConfig from ``dataclasses.asdict`` output (e.g. tuned JSON)."""
    d = dict(d)
    conn = ConnectorConfig(**d.pop("conn"))
    score = ScoreConfig(**d.pop("score"))
    return MatcherConfig(conn=conn, score=score, **d)


@dataclass
class Gap:
    t0: int
    t1: int
    conn: Connector
    N: int


@dataclass
class MatchResult:
    route: list[int]
    point_edge: list[int | None]  # chosen edge per input point (None: no candidate)
    point_pos: list[int | None]  # index into ``route`` of each point's edge
    seg_starts: list[int]  # route index where each connected segment starts
    gaps: list[Gap]
    n_segments: int
    n_no_candidate: int
    connector_counts: list[int] = field(default_factory=list)
    cands: list[list[Candidate]] = field(default_factory=list)  # candidates of each point

    def pieces(self) -> list[list[int]]:
        """The route split into its connected segments."""
        b = [*self.seg_starts, len(self.route)]
        return [self.route[b[i] : b[i + 1]] for i in range(len(self.seg_starts))]

    @property
    def broken(self) -> bool:
        return self.n_segments > 1

    @property
    def failed(self) -> bool:
        return len(self.route) == 0


class Matcher:
    def __init__(
        self,
        graph: RoadGraph,
        cfg: MatcherConfig,
        hist: HistoryIndex | None = None,
        router: Router | None = None,
    ):
        if cfg.uses_history and hist is None:
            raise ValueError(f"preset {cfg.name} needs a HistoryIndex")
        self.g = graph
        self.cfg = cfg
        self.hist = hist if cfg.uses_history else None
        self.router = router or Router(graph)
        self.fpm = (
            FpMatcher(graph, cfg, fp_index_for(hist), self.router) if cfg.decoder == "fp" else None
        )
        self.htmm = (
            HtmmMatcher(graph, cfg, hp_index_for(hist), self.router)
            if cfg.decoder == "htmm"
            else None
        )
        self._ext = None  # FMM-library backend, created on first use (or set by tests)
        self._ext_backend = None

    def _stats(self, a: Candidate, b: Candidate) -> PairStats:
        if self.hist is None or self.htmm is not None:  # HTMM reads history through HpIndex
            return EMPTY
        return self.hist.query(a.edge, b.edge)

    def limit(self, gc: float) -> float:
        """Maximum connector length for a GPS gap of straight-line length ``gc``."""
        return gc * self.cfg.route_factor + self.cfg.route_extra

    def pair_connectors(
        self, a: Candidate, b: Candidate, limit: float, st: PairStats, dt: float | None = None
    ) -> list[Connector]:
        """Connectors the matcher may choose between candidates a and b.

        ``dt``: time between the two GPS points (s); only HTMM uses it (Eq. 5, 9).
        """
        if self.htmm is not None:  # HTMM has exactly one local path per candidate pair
            c = self.htmm.local_path(a, b, limit, dt)
            return [c] if c is not None else []
        if self.fpm is not None:  # FP-M has exactly one route per candidate pair
            c = self.fpm.complement(a, b, limit)
            return [c] if c is not None else []
        conns = build_connectors(self.g, self.router, self.hist, a, b, limit, self.cfg.conn)
        if self.cfg.decoder == "greedy":
            # legacy EFM: the history chain if the pair has enough support, else shortest path
            efm = [c for c in conns if "efm" in c.sources]
            if efm and st.N >= self.cfg.min_support:
                return efm[:1]
            return [c for c in conns if "sp" in c.sources][:1]
        if self.cfg.hard_select and st.N > 0:
            # hard selector (EFM-like): keep only the most supported history connector for
            # this pair; ties -> the EFM-chain one, then the first found
            hc = [c for c in conns if c.sources & HISTORY_SOURCES]
            if hc:
                conns = [max(hc, key=lambda c: (st.routes.get(c.inner, 0), "efm" in c.sources))]
        return conns

    def coverage(
        self, xy: np.ndarray, res: MatchResult, ref: list[int], pos: list, t=None
    ) -> list[dict]:
        """Lattice diagnostics against a reference route, per pair of consecutive points k.

        cand_a / cand_b: the reference edge of point k / k+1 is among its candidates.
        conn_hit: both are, and the reference sub-route is among the connectors the matcher
        could choose for that pair (the best achievable choice exists in the lattice).
        n_conn: number of such connectors. Uses the reference, so diagnostics only.
        """
        xy = np.asarray(xy, dtype=float)
        out = []
        if self.cfg.decoder in EXT_DECODERS:
            return out  # no lattice to inspect
        for k in range(len(xy) - 1):
            p0, p1 = pos[k], pos[k + 1]
            if p0 is None or p1 is None or p0 < 0 or p1 < 0 or p1 < p0:
                continue
            ca = next((c for c in res.cands[k] if c.edge == ref[p0]), None)
            cb = next((c for c in res.cands[k + 1] if c.edge == ref[p1]), None)
            hit, n = False, 0
            if ca is not None and cb is not None:
                gc = float(np.linalg.norm(xy[k + 1] - xy[k]))
                dt = float(t[k + 1] - t[k]) if t is not None else None
                conns = self.pair_connectors(ca, cb, self.limit(gc), self._stats(ca, cb), dt)
                target = tuple(ref[p0 : p1 + 1])
                hit, n = any(c.edges == target for c in conns), len(conns)
            out.append(
                dict(k=k, cand_a=ca is not None, cand_b=cb is not None, conn_hit=hit, n_conn=n)
            )
        return out

    def _pick_greedy(self, xy: np.ndarray, t: int, cands: list[Candidate]) -> Candidate:
        """Legacy EFM edge assignment: nearest edge whose direction agrees with the GPS
        movement (|Δheading| <= heading_tol), else the nearest edge."""
        lo, hi = max(t - 1, 0), min(t + 1, len(xy) - 1)
        d = xy[hi] - xy[lo]
        if np.hypot(*d) < 5.0:  # not moving: heading unknown
            return cands[0]
        gh = np.degrees(np.arctan2(d[0], d[1])) % 360.0
        ok = [
            c
            for c in cands
            if abs((self.g.edge_heading[c.edge] - gh + 180) % 360 - 180) <= self.cfg.heading_tol
        ]
        return ok[0] if ok else cands[0]

    def _match_greedy(self, xy: np.ndarray) -> MatchResult:
        """Legacy EFM pipeline (paper, re-implemented): one edge per point, then fill each gap
        with the EFM chain (or the shortest path) — no lattice, no global optimisation."""
        cfg = self.cfg
        T = len(xy)
        all_c = [find_candidates(self.g, x, y, cfg.radius, cfg.max_cands) for x, y in xy]
        valid = [t for t in range(T) if all_c[t]]
        pick = {t: self._pick_greedy(xy, t, all_c[t]) for t in valid}
        route: list[int] = []
        point_edge: list[int | None] = [None] * T
        point_pos: list[int | None] = [None] * T
        seg_starts: list[int] = []
        gaps: list[Gap] = []
        prev = None
        for t in valid:
            b = pick[t]
            point_edge[t] = b.edge
            conns: list[Connector] = []
            if prev is not None:
                a = pick[prev]
                gc = float(np.linalg.norm(xy[t] - xy[prev]))
                st = self._stats(a, b)
                conns = self.pair_connectors(a, b, self.limit(gc), st)
            if prev is None or not conns:  # start, or no connector: new segment
                seg_starts.append(len(route))
                route.append(b.edge)
            else:
                c = conns[0]
                route.extend(c.edges[1:] if c.edges[0] == route[-1] else c.edges)
                gaps.append(Gap(prev, t, c, st.N))
            point_pos[t] = len(route) - 1
            prev = t
        return MatchResult(
            route=route,
            point_edge=point_edge,
            point_pos=point_pos,
            seg_starts=seg_starts,
            gaps=gaps,
            n_segments=len(seg_starts),
            n_no_candidate=T - len(valid),
            cands=[[pick[t]] if t in pick else [] for t in range(T)],
        )

    def prepare(self) -> None:
        """Load what the matcher needs before workers fork (FMM library network/UBODT)."""
        if self.cfg.decoder in EXT_DECODERS and self._ext is None:
            self._ext = self._ext_backend or library_backend(self.cfg)

    def _match_ext(self, xy: np.ndarray, t: np.ndarray | None) -> MatchResult:
        """FMM / ST-M through the FMM library, cut into connected pieces (see fmm_ext)."""
        if self._ext is None:
            self._ext = self._ext_backend or library_backend(self.cfg)
        T = len(xy)
        route: list[int] = []
        point_edge: list[int | None] = [None] * T
        point_pos: list[int | None] = [None] * T
        seg_starts: list[int] = []
        gaps: list[Gap] = []
        for s, e, cpath, idx in match_pieces(xy, t, self._ext):
            off = len(route)
            seg_starts.append(off)
            route.extend(cpath)
            for k, i in enumerate(idx[: e - s]):
                point_edge[s + k] = cpath[i]
                point_pos[s + k] = off + i
            for k in range(s, e - 1):
                i0, i1 = point_pos[k] - off, point_pos[k + 1] - off  # type: ignore[operator]
                if i1 < i0:
                    continue
                edges = tuple(cpath[i0 : i1 + 1])
                c = Connector(edges, self.g.path_length(edges[1:-1]), {self.cfg.decoder})
                gaps.append(Gap(k, k + 1, c, 0))
        return MatchResult(
            route=route,
            point_edge=point_edge,
            point_pos=point_pos,
            seg_starts=seg_starts,
            gaps=gaps,
            n_segments=len(seg_starts),
            n_no_candidate=sum(p is None for p in point_pos),
        )

    def match(self, xy: np.ndarray, t: np.ndarray | None = None) -> MatchResult:
        """``t``: GPS times (s); used by ST-M (path search bound) and HTMM (Eq. 5, 9)."""
        cfg = self.cfg
        xy = np.asarray(xy, dtype=float)
        times, htmm = t, self.htmm
        if cfg.decoder == "greedy":
            return self._match_greedy(xy)
        if cfg.decoder in EXT_DECODERS:
            return self._match_ext(xy, t)
        if self.fpm is not None:
            return self.fpm.match(xy)
        T = len(xy)
        cands = [find_candidates(self.g, x, y, cfg.radius, cfg.max_cands) for x, y in xy]
        valid = [t for t in range(T) if cands[t]]
        segments: list[list[tuple[int, list | None]]] = []  # per segment: [(t, backptrs)]
        seg: list[tuple[int, list | None]] = []
        score: np.ndarray | None = None
        prev = None
        conn_counts: list[int] = []

        def close() -> None:
            if seg:
                segments.append((list(seg), score.copy()))  # type: ignore[union-attr]

        for t in valid:
            if htmm is not None:
                em = htmm.emissions(xy, t, cands[t])
            else:
                em = np.array([emission_logp(c.dist, cfg.score.sigma) for c in cands[t]])
            if prev is None:
                score, seg, prev = em, [(t, None)], t
                continue
            gc = float(np.linalg.norm(xy[t] - xy[prev]))
            limit = self.limit(gc)
            new = np.full(len(cands[t]), -math.inf)
            bp: list = [None] * len(cands[t])
            dt = float(times[t] - times[prev]) if times is not None else None
            if htmm is None:  # HTMM needs a shortest path only where history has no path
                tails = {int(self.g.edge_u[b.edge]) for b in cands[t]}
                for a in cands[prev]:  # one bounded search per head node, stopping at the tails
                    self.router.prefetch(int(self.g.edge_v[a.edge]), limit, tails)
            for i, a in enumerate(cands[prev]):
                if not math.isfinite(score[i]):  # type: ignore[index]
                    continue
                for j, b in enumerate(cands[t]):
                    st = self._stats(a, b)
                    conns = self.pair_connectors(a, b, limit, st, dt)
                    if not conns:
                        continue
                    conn_counts.append(len(conns))
                    best_s, best_c = -math.inf, None
                    for c in conns:
                        if htmm is not None:
                            s = float(c.score)  # type: ignore[arg-type]
                        else:
                            s = transition_score(c.length, gc, c.inner, st, cfg.score)
                        if s > best_s:
                            best_s, best_c = s, c
                    tot = score[i] + best_s + em[j]  # type: ignore[index]
                    if tot > new[j]:
                        new[j] = tot
                        N = st.N if htmm is None else htmm.support(a.edge, b.edge)
                        bp[j] = (i, best_c, N)
            if not np.isfinite(new).any():
                close()
                score, seg = em, [(t, None)]
            else:
                score = new
                seg.append((t, bp))
            prev = t
        close()

        point_edge: list[int | None] = [None] * T
        point_pos: list[int | None] = [None] * T
        seg_starts: list[int] = []
        gaps: list[Gap] = []
        route: list[int] = []
        for seg_items, final in segments:
            j = int(np.argmax(final))
            chosen: list[tuple[int, int]] = []
            seg_gaps: list[Gap] = []
            for k in range(len(seg_items) - 1, -1, -1):
                t, bps = seg_items[k]
                chosen.append((t, j))
                if bps is not None:
                    i, c, N = bps[j]
                    seg_gaps.append(Gap(seg_items[k - 1][0], t, c, N))
                    j = i
            chosen.reverse()
            seg_gaps.reverse()
            for t, j in chosen:
                point_edge[t] = cands[t][j].edge
            seg_route = [cands[chosen[0][0]][chosen[0][1]].edge]
            point_pos[chosen[0][0]] = len(route)
            for gp in seg_gaps:
                e = gp.conn.edges
                seg_route.extend(e[1:] if e[0] == seg_route[-1] else e)
                point_pos[gp.t1] = len(route) + len(seg_route) - 1
            seg_starts.append(len(route))
            route.extend(seg_route)
            gaps.extend(seg_gaps)
        return MatchResult(
            route=route,
            point_edge=point_edge,
            point_pos=point_pos,
            seg_starts=seg_starts,
            gaps=gaps,
            n_segments=len(segments),
            n_no_candidate=T - len(valid),
            connector_counts=conn_counts,
            cands=cands,
        )
