"""Tests of the LRD mode-of-inheritance module (hapdc.lrd). Run: python -m pytest tests"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from hapdc import lrd, scan  # noqa: E402

# 5 haplotype classes; the causal allele is carried by classes 1 and 3
PATS = np.array([[0, 0, 0, 0, 0], [1, 1, 0, 0, 1], [0, 1, 1, 0, 0], [1, 0, 1, 1, 1], [0, 0, 0, 1, 0]], np.int8)
CARRIER = np.array([0, 1, 0, 1, 0])
FREQ = np.array([0.30, 0.20, 0.20, 0.15, 0.15])
META = [("1", "m%d" % j, j + 1, "A", "C") for j in range(PATS.shape[1])]


def _data(n, k, beta, seed):
    rng = np.random.default_rng(seed)
    h = rng.choice(len(PATS), size=(n, 2), p=FREQ)
    H = np.empty((2 * n, PATS.shape[1]), np.int8)
    H[0::2], H[1::2] = PATS[h[:, 0]], PATS[h[:, 1]]
    g = CARRIER[h].sum(1)
    y = beta * ((g - 1) + k * (g == 1)) + rng.normal(size=n)
    X = rng.normal(size=(n, n // 4)); K = X @ X.T / X.shape[1]
    S, U = np.linalg.eigh(K)
    return H, y, U, np.clip(S, 1e-6, None)


def _unit_fit(n, k, beta, seed):
    H, y, U, S = _data(n, k, beta, seed)
    sc = scan.Scan(H, META, U, S, y)
    u = lrd.Unit(sc, 0, PATS.shape[1])
    assert u.ok and u.nk == len(PATS)
    yy = sc._design_matrix(None, 0)[:, 0]
    return u, u.fit(yy)


def test_mode_label_boundaries():
    lab = lrd.mode_label
    assert lab(-1.3) == "under-dominance-like" and lab(-1.25) == "recessive-like"
    assert lab(-0.5) == "partial/intermediate" and lab(0.5) == "partial/intermediate"
    assert lab(0.51) == "dominant-like" and lab(1.25) == "dominant-like" and lab(1.26) == "over-dominance-like"
    assert lab(float("nan")) == "k not estimable"


def test_bh_matches_definition():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    q = lrd.bh(p)
    assert np.isnan(q[3])
    # sorted p 0.01, 0.03, 0.04, 0.5 (m = 4): raw 0.04, 0.06, 0.0533, 0.5 -> step-up min 0.04, 0.0533, 0.0533, 0.5
    np.testing.assert_allclose(q[[0, 2, 1, 4]], [0.04, 0.16 / 3, 0.16 / 3, 0.5])


def test_partition_recovers_carrier_split():
    al = np.array([-0.2, 0.3, -0.2, 0.3, -0.2]); fr = FREQ
    astar, P, hi = lrd.partition(al, fr)
    assert sorted(hi.tolist()) == [1, 3]
    np.testing.assert_allclose([astar, P], [0.5, 0.35])


def test_k_recovered_recessive_and_dominant():
    # large n, strong effect: k_hat close to the planted k with the right sign, DOM1 significant
    for k in (-1.0, 1.0):
        _, (o, _) = _unit_fit(4000, k, 0.6, seed=1 if k < 0 else 2)
        assert o["pDOM1"] < 1e-6, o
        assert abs(o["k"] - k) < 0.3, o
        assert abs(o["k_plug"] - k) < 0.3, o


def test_dom1_uniform_under_additivity():
    # additive causal allele: DOM1 p-values roughly uniform (rejection at 0.05 within binomial noise)
    ps = [_unit_fit(400, 0.0, 0.5, seed=100 + s)[1][0]["pDOM1"] for s in range(200)]
    ps = np.array([p for p in ps if np.isfinite(p)])
    assert len(ps) > 180
    rej = (ps < 0.05).mean()
    assert rej < 0.05 + 3 * np.sqrt(0.05 * 0.95 / len(ps)), rej


def test_bootstrap_ci_covers_and_stability_rule():
    u, (o, fr) = _unit_fit(3000, -1.0, 0.6, seed=7)
    bo = u.boot(fr[0], fr[1], 100, np.random.default_rng(0))
    assert bo["k_boot_ok"] >= 50 and bo["k_lo"] < -1.0 < bo["k_hi"] or bo["k_lo"] < o["k"] < bo["k_hi"]
    assert lrd.stable(dict(o, **bo), 100)


if __name__ == "__main__":
    for nm, f in list(globals().items()):
        if nm.startswith("test_"):
            f(); print("ok", nm)
