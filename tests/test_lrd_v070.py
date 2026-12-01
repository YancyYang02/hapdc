"""Regression tests of the 0.7.0 LRD corrections, on the external-review
counterexamples (ledger sections 9-11 and 14; cluster lrd_da_v081/test_v081.py,
ported from the runner-side fix to the package). Run: python -m pytest tests"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from hapdc import core, lrd, scan  # noqa: E402

LRDK = ("pDOM1", "theta", "k", "k_plug")
PATTERNS = np.array([[0, 0], [0, 1], [1, 1]], np.int8)


def _same(a, b):
    return all((np.isnan(a[k]) and np.isnan(b[k])) or np.isclose(a[k], b[k], rtol=1e-10, atol=1e-12) for k in LRDK)


def _cat(k):
    return 0 if k < -1.25 else 1 if k < -0.5 else 2 if k <= 0.5 else 3 if k <= 1.25 else 4


def test_s9_partial_collinearity_is_not_testable_and_parameterisation_free():
    pairs = np.repeat(np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]), [30] * 6, axis=0)
    H = PATTERNS[pairs].reshape(-1, 2); dos = np.eye(3)[pairs].sum(1)
    n = len(pairs); meta = [("1", "s1", 100, "A", "C"), ("1", "s2", 200, "A", "C")]; U = np.eye(n); S = np.ones(n)
    z = np.random.default_rng(904).normal(size=n)
    C1 = np.column_stack([dos[:, 0], z]); C2 = np.column_stack([dos[:, 0] + z, dos[:, 0] - z]); prelim = dos[:, 0] + z
    u1 = lrd.Unit(scan.Scan(H, meta, U, S, prelim, covar=C1), 0, 2)
    u2 = lrd.Unit(scan.Scan(H, meta, U, S, prelim, covar=C2), 0, 2)
    assert u1.dfa == u2.dfa == u1.nk - 2
    for seed in range(50):
        y = 1.8 * dos[:, 0] + .45 * dos[:, 1] + .2 * (dos[:, 0] == 1) + np.random.default_rng(seed).normal(size=n)
        v1, f1 = u1.fit(y * u1.w); v2, f2 = u2.fit(y * u2.w)
        assert _same(v1, v2) and v1["lrd_testable"] == 0 == v2["lrd_testable"] and f1 is None and f2 is None
        assert "not identifiable" in v1["lrd_reason"]


def _missing_class_data():
    pairs = np.repeat(np.array([[0, 0], [0, 1], [1, 1], [0, 2], [1, 2]]), [30, 40, 35, 25, 25], axis=0)
    H = PATTERNS[pairs].reshape(-1, 2); n = len(pairs); U = np.eye(n); S = np.ones(n)
    meta = [("1", "x", 100, "A", "C"), ("1", "y", 200, "A", "C")]
    vals = np.array([0., .55, 2.8]); cv = vals[pairs]
    y = cv.sum(1) + .3 * cv.prod(1) + np.random.default_rng(24).normal(0, .3, n)
    return H, meta, U, S, y


def test_s11_1_missing_homozygote_class_gives_no_k_plug():
    H, meta, U, S, y = _missing_class_data()
    rows = []
    for shift in (0., 10.):
        m = scan.Scan(H, meta, U, S, y + shift); u = lrd.Unit(m, 0, 2)
        o, _ = u.fit(m._design_matrix(None, 0)[:, 0]); rows.append(o)
    for o in rows:
        assert np.isnan(o["k_plug"]) and o["k_plug_reason"] and o["k_extrapolated"] == 1, o
        assert min(o["n_hom_A"], o["n_het"], o["n_hom_B"]) < lrd.MINC_PLUG
    assert np.isclose(rows[0]["k"], rows[1]["k"]) and np.isclose(rows[0]["pDOM1"], rows[1]["pDOM1"])


def test_s11_2_dosages_in_covariates_scan_and_unit_agree():
    H, meta, U, S, y = _missing_class_data()
    Dd = core.window_design(H, .05, 5)["dos"]
    m = scan.Scan(H, meta, U, S, y, covar=Dd[:, :2]); u = lrd.Unit(m, 0, 2)
    o, fr = u.fit(m._design_matrix(None, 0)[:, 0])
    s = m.run(blocks=[(0, 2)], need={"LRD", "DOM1"}, verbose=False)
    assert o["lrd_testable"] == 0 and fr is None
    assert not bool(s["V"]["DOM1"][0]) and not bool(s["V"]["LRD"][0])


def test_s10_1_bootstrap_interval_invariant_to_eigenvector_signs():
    n = 96
    pairs = np.repeat(np.array([[0, 0], [0, 1], [1, 1]]), [27, 47, 22], axis=0)
    H = np.array([[0, 0], [1, 1]], np.int8)[pairs].reshape(-1, 2); g = pairs.sum(1)
    S = np.linspace(.25, 1.75, n); U = np.eye(n); rng = np.random.default_rng(20261129)
    y = .65 * (g - 1) + .65 * (g == 1) + np.sqrt(S + .55) * rng.normal(size=n)
    meta = [("1", "m1", 100, "A", "G"), ("1", "m2", 101, "C", "T")]
    out = {}
    for lab, sg in (("original", np.ones(n)), ("alternating", np.where(np.arange(n) % 2, 1., -1.))):
        m = scan.Scan(H, meta, U * sg, S, y); u = lrd.Unit(m, 0, 2); o, fr = u.fit(m._design_matrix(None, 0)[:, 0])
        out[lab] = dict(o, **u.boot(fr[0], fr[1], 400, np.random.default_rng(8431)))
    a, b = out["original"], out["alternating"]
    assert np.isclose(a["k"], b["k"]) and np.isclose(a["pDOM1"], b["pDOM1"])
    assert np.isclose(a["k_lo"], b["k_lo"]) and np.isclose(a["k_hi"], b["k_hi"]), (a["k_lo"], b["k_lo"])


def test_s10_2_duplicate_unit_shares_bootstrap_and_is_order_free():
    n = 96
    pairs = np.repeat(np.array([[0, 0], [0, 1], [1, 1]]), [27, 47, 22], axis=0)
    H = np.array([[0, 0], [1, 1]], np.int8)[pairs].reshape(-1, 2); g = pairs.sum(1)
    S = np.linspace(.25, 1.75, n); U = np.eye(n)
    y = .65 * (g - 1) + .65 * (g == 1) + np.sqrt(S + .55) * np.random.default_rng(20261129).normal(size=n)
    meta = [("1", "m1", 100, "A", "G"), ("1", "m2", 101, "C", "T")]
    m = scan.Scan(H, meta, U, S, y); zz = m._design_matrix(None, 0)[:, 0]
    r1 = lrd.anchor_eval(m, (0, 2, [(0, 2)]), zz, 200, 17, np.array([100, 101]))
    r2 = lrd.anchor_eval(m, (0, 2, [(0, 2)]), zz, 200, 17, np.array([100, 101]))
    a, b = r1["primary"], r1["anchor"]
    assert b["same_unit_as_primary"] == 1
    assert a["k_lo"] == b["k_lo"] and a["k_hi"] == b["k_hi"]
    assert r2["primary"]["k_lo"] == a["k_lo"] and r2["primary"]["k_hi"] == a["k_hi"]


def test_s14_near_tied_split_is_never_resolved():
    counts = [30, 60, 60, 30, 60, 30]; classes = np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]])
    pairs = np.repeat(classes, counts, axis=0); H = PATTERNS[pairs].reshape(-1, 2)
    n = len(pairs); S = np.ones(n); U = np.eye(n); meta = [("1", "m1", 100, "A", "G"), ("1", "m2", 101, "C", "T")]
    noise = np.random.default_rng(914).normal(0, .7, n)
    for pp in classes:
        use_ = (pairs == pp).all(1); noise[use_] -= noise[use_].mean()
    for eps in (-1e-9, 1e-9):
        add = np.array([-1., eps, 1.]); add -= add.mean(); mm = add[pairs]; y = mm.sum(1) - .7 * mm.prod(1) + noise
        m = scan.Scan(H, meta, U, S, y); u = lrd.Unit(m, 0, 2); o, fr = u.fit(m._design_matrix(None, 0)[:, 0])
        o.update(u.boot(fr[0], fr[1], 300, np.random.default_rng(17)))
        st = lrd.stable(o, 300)
        assert lrd.mode_resolved(o, st).startswith("unresolved"), (eps, o["split_boot_agree"], o["k_lo"], o["k_hi"])
        assert o["split_gap_rel"] < 0.05


def test_no_bootstrap_is_never_stable():
    o = dict(k=-1.0, k_boot_ok=0, k_boot_frac_abs_gt5=np.nan)
    assert not lrd.stable(o, 0)
    rows = lrd.finish([dict(locus="L1", chrom="1", lead_start=1, lead_end=2, lead_p=1e-9, reproduced=True,
                            primary=dict(o, pDOM1=1e-10, lrd_testable=1))], 0, 0.05)
    ci = lrd.COLS.index
    assert rows[0][ci("nonadditive")] == 1 and rows[0][ci("k_stable")] == 0
    assert rows[0][ci("mode_resolved")].startswith("unresolved")


def test_untestable_locus_gets_no_q_value_or_call():
    pr = dict(pDOM1=float("nan"), k=float("nan"), lrd_testable=0, lrd_reason="additive haplotype effects not identifiable")
    rows = lrd.finish([dict(locus="L1", chrom="1", lead_start=1, lead_end=2, lead_p=1e-9, reproduced=True, primary=pr),
                       dict(locus="L2", chrom="1", lead_start=5, lead_end=6, lead_p=1e-9, reproduced=True,
                            primary=dict(pDOM1=0.04, k=0.1, lrd_testable=1))], 500, 0.05)
    ci = lrd.COLS.index
    assert rows[0][ci("nonadditive")] == 0 and not np.isfinite(rows[0][ci("q_DOM1")])
    assert np.isclose(rows[1][ci("q_DOM1")], 0.04)      # BH family = testable loci only


def test_tied_rare_copy_products_are_expected_indicators():
    # a rare haplotype at Hamming distance 1 from two equally frequent classes is shared 1/2:1/2
    H = np.array([[0, 0, 0]] * 40 + [[1, 1, 0]] * 40 + [[1, 0, 0]] * 2, np.int8)
    a1, a2, seqs = core.copy_membership(np.vstack([H, H[::-1]]).reshape(-1, 3)[: 2 * 41], 0.05)
    d = core.window_design(np.vstack([H, H[::-1]]).reshape(-1, 3)[: 2 * 41], 0.05, 1)["dos"]
    np.testing.assert_allclose(a1 + a2, d)
    Z, ia, ib = core.diplotype_products(a1, a2)
    # per-individual diplotype masses sum to 1 (expected indicators), unlike the dosage products
    np.testing.assert_allclose(Z.sum(1), 1.0)
