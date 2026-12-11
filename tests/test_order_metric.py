"""Amendment 05: order-aware (weighted LCS) route metric."""

import itertools
import random

import pytest

from hmm_hist.metrics import length_prf, order_prf, weighted_lcs


class G:
    def __init__(self, lengths):
        self.edge_len = lengths


def brute_lcs(a, b, w):
    """Exhaustive maximum weight common subsequence (small inputs)."""
    best = 0.0
    for k in range(len(a) + 1):
        for ia in itertools.combinations(range(len(a)), k):
            sub = [a[i] for i in ia]
            # greedy embedding is not enough with weights; try all embeddings in b
            for jb in itertools.combinations(range(len(b)), k):
                if [b[j] for j in jb] == sub:
                    best = max(best, sum(w[j] for j in jb))
    return best


def test_identical_routes_score_one():
    g = G({1: 10.0, 2: 20.0, 3: 5.0})
    assert order_prf(g, [1, 2, 3], [1, 2, 3]) == pytest.approx((1.0, 1.0, 1.0))


def test_order_matters_while_length_f_does_not():
    g = G({1: 10.0, 2: 20.0, 3: 30.0})
    assert length_prf(g, [3, 2, 1], [1, 2, 3])[2] == pytest.approx(1.0)
    p, r, f = order_prf(g, [3, 2, 1], [1, 2, 3])
    assert p == pytest.approx(30 / 60) and r == pytest.approx(30 / 60) and f == pytest.approx(0.5)


def test_repeated_edges_and_empty():
    g = G({1: 1.0, 2: 2.0})
    # gt traverses 1 twice; pred once: overlap 1 (+2)
    assert order_prf(g, [1, 2], [1, 2, 1])[1] == pytest.approx(3 / 4)
    assert order_prf(g, [], [1, 2]) == (0.0, 0.0, 0.0)
    assert order_prf(g, [1], []) == (0.0, 0.0, 0.0)


def test_never_exceeds_length_f_and_matches_brute_force():
    rng = random.Random(0)
    lengths = {e: rng.uniform(1, 50) for e in range(6)}
    g = G(lengths)
    for _ in range(300):
        a = [rng.randrange(6) for _ in range(rng.randint(0, 7))]
        b = [rng.randrange(6) for _ in range(rng.randint(0, 7))]
        w = [lengths[e] for e in b]
        assert weighted_lcs(a, b, w) == pytest.approx(brute_lcs(a, b, w))
        assert order_prf(g, a, b)[2] <= length_prf(g, a, b)[2] + 1e-12
