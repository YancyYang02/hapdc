"""Regression tests for the five LRD issues of the external review of 2026-11-28
(fixed in 0.7.0.dev1). Run: python -m pytest tests"""
import csv
import glob
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from hapdc import lrd, scan  # noqa: E402
from test_regressions import _cli, _cli_raw, _write_vcf  # noqa: E402


def _expected_fit(fr, p_in_class, a, d):
    """LRD formulas of Unit.fit applied to the exact HWE diplotype means (no noise)."""
    k = len(fr); cells = [(i, j) for i in range(k) for j in range(i, k)]
    w = np.array([fr[i] * fr[j] * (1 if i == j else 2) for i, j in cells])
    g = {0: -a, 1: d, 2: a}
    y = np.array([(1 - p_in_class[i]) * (1 - p_in_class[j]) * g[0]
                  + (p_in_class[i] * (1 - p_in_class[j]) + p_in_class[j] * (1 - p_in_class[i])) * g[1]
                  + p_in_class[i] * p_in_class[j] * g[2] for i, j in cells])
    D = np.zeros((len(cells), k))
    for r, (i, j) in enumerate(cells):
        D[r, i] += 1; D[r, j] += 1
    X = np.column_stack([np.ones(len(cells)), D]); W = np.sqrt(w); Xa = X * W[:, None]
    cf = np.linalg.lstsq(Xa, y * W, rcond=None)[0][1:]
    frv = np.asarray(fr, float); al = cf - (frv @ cf) / frv.sum()
    q = np.array([al[i] * al[j] for i, j in cells]) * W
    hq = q - Xa @ np.linalg.lstsq(Xa, q, rcond=None)[0]
    ry = y * W - Xa @ np.linalg.lstsq(Xa, y * W, rcond=None)[0]
    theta = (hq @ ry) / (hq @ hq)
    astar, P, _ = lrd.partition(al, frv)
    d_ = -theta * astar ** 2 / 2; a_ = astar - d_ * (1 - 2 * P)
    return a_, d_


def test_orientation_strong_overdominance_exact():
    # complete tagging, trait-increasing allele at 0.8, true k = 2: the higher additive
    # group carries the DEcreasing allele (average effect a + d(1-2p) = -0.2 < 0)
    a_, d_ = _expected_fit([0.2, 0.8], [0.0, 1.0], 1.0, 2.0)
    assert abs(a_ + 1.0) < 1e-9 and abs(d_ - 2.0) < 1e-9
    assert abs(d_ / abs(a_) - 2.0) < 1e-9


def test_orientation_strong_overdominance_unit():
    rng = np.random.default_rng(5)
    n = 6000
    pats = np.array([[0, 0, 0], [1, 1, 1]], np.int8)            # class 1 = increasing allele, freq 0.8
    h = rng.choice(2, size=(n, 2), p=[0.2, 0.8])
    H = np.empty((2 * n, 3), np.int8); H[0::2], H[1::2] = pats[h[:, 0]], pats[h[:, 1]]
    g = h.sum(1)
    y = 0.4 * ((g - 1) + 2.0 * (g == 1)) + rng.normal(size=n)
    S, U = np.ones(n), np.eye(n)
    sc = scan.Scan(H, [("1", "m%d" % j, j + 1, "A", "C") for j in range(3)], U, S, y)
    u = lrd.Unit(sc, 0, 3)
    o, _ = u.fit(sc._design_matrix(None, 0)[:, 0])
    assert np.isfinite(o["k"]) and o["a"] > 0, o
    assert abs(o["k"] - 2.0) < 0.5, o
    assert abs(o["P"] - 0.8) < 0.02, o                          # re-oriented: increasing-allele frequency
    assert np.isfinite(o["k_plug"]) and abs(o["k_plug"] - 2.0) < 0.5, o


def test_incomplete_tagging_is_not_a_lower_bound():
    # marker classes 0.8 / 0.2, latent allele probability 0.4 / 1.0, true k = 2 -> k = 6
    a_, d_ = _expected_fit([0.8, 0.2], [0.4, 1.0], 1.0, 2.0)
    assert d_ / abs(a_) > 5.5
    doc = lrd.__doc__ or ""
    assert "NOT a bound" in doc and "lower bound." not in doc.replace("NOT a bound", "")


def test_nonreproduced_rows_carry_no_call():
    # 0.7.0 schema: a call needs lrd_testable = 1; labels are mode_point_estimate / mode_resolved
    prim = dict(pDOM1=1e-8, k=-1.0, k_lo=-1.2, k_hi=-0.8, boot_B=500, k_boot_ok=500, k_boot_frac_abs_gt5=0.0,
                lrd_testable=1, split_boot_agree=0.99)
    good = [dict(locus="L001", chrom="1", lead_start=1, lead_end=2, lead_p=1e-9, reproduced=True, primary=prim)]
    bad = [dict(locus="L002", chrom="1", lead_start=5, lead_end=6, lead_p=1e-9, reproduced=False,
                primary=dict(prim, pDOM1=1e-12))]
    ci = lrd.COLS.index
    rg = lrd.finish(good, 500, 0.05); rb = lrd.diagnostic_rows(bad)
    assert rg[0][ci("nonadditive")] == 1 and rg[0][ci("mode_point_estimate")] == "recessive-like"
    assert rg[0][ci("mode_resolved")] == "recessive-like" and rg[0][ci("k_direction")] == "k<0"
    for c in ("nonadditive", "mode_point_estimate", "mode_resolved", "q_DOM1", "k", "pDOM1"):
        assert rb[0][ci(c)] in ("", None), (c, rb[0][ci(c)])
    assert "not reproduced" in rb[0][ci("error")]


# [0.7.1 retired] test_merge_refreshes_extra_statistic_flags: see FIXLOG.md


def test_package_metadata_version_matches_module():
    import re
    from hapdc import __version__
    t = open(os.path.join(os.path.dirname(HERE), "pyproject.toml"), encoding="utf-8").read()
    assert re.search(r'^version = "([^"]+)"', t, re.M).group(1) == __version__
