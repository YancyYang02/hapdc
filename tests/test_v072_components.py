"""hapdc 0.7.2: component attribution columns of the anchor table."""
import csv
import json
import math
from pathlib import Path

import numpy as np

import fixture071 as F
from hapdc import cli
from hapdc import ms as M

COMP_COLS = ["P_" + q for q in M.COMP_LABELS]


def rows(p):
    return list(csv.DictReader(open(p), delimiter="\t"))


def test_header_appends_component_columns_after_0_7_1_layout():
    old = ("chrom", "start_bp", "end_bp", "n_markers", "P", "lead_scale", "lead_unit_start", "lead_unit_end",
           "P_nonadditive", "sig_bonf", "first_marker", "last_marker", "testable")
    assert cli.ANCHOR_COLS[:13] == old
    assert list(cli.ANCHOR_COLS[13:]) == ["lead_component"] + COMP_COLS
    assert M.COMP_LABELS == ("SNP", "A_joint", "CELL_F", "SACAT", "NADD_F", "MODEMAX")


def test_component_columns_are_valid_and_consistent():
    A = F.analysis()
    t = A["ms"]["all"] / "y.anchors.tsv"
    R = rows(t)
    assert R
    for r in R:
        lc = r["lead_component"]
        assert lc in M.COMP_LABELS or (lc == "none" and r["testable"] == "0")
        # a single-marker lead unit is labelled SNP, and only then
        assert (lc == "SNP") == (r["lead_scale"] == "SNP")
        for c in COMP_COLS:
            v = float(r[c])
            assert math.isfinite(v) and 0 < v <= 1
    s = json.loads((A["ms"]["all"] / "y.summary.json").read_text())
    cnt = s["lead_component_sig"]
    assert set(cnt) == set(M.COMP_LABELS)
    assert sum(cnt.values()) == s["n_sig"]
    sig = [r for r in R if r["sig_bonf"] == "1"]
    for q in M.COMP_LABELS:
        assert cnt[q] == sum(r["lead_component"] == q for r in sig)


def test_components_do_not_change_statistic_m(tmp_path):
    """The attribution is computed after M and must leave every 0.7.1 column
    byte-identical: rerun the scan with components switched off."""
    A = F.analysis()
    orig = M.ms_scan

    def off(*a, **k):
        k["components"] = False
        r = orig(*a, **k)
        n = len(r["which"])
        r["lead_component"] = np.array(["none"] * n, dtype=object)
        r["P_COMP"] = {q: np.ones(n) for q in M.COMP_LABELS}
        return r

    M.ms_scan = off
    try:
        assert cli.main(["ms", str(A["prep"]), str(tmp_path / "o"), "0", "--jobs", "1"] + F.MS_OPTS) == 0
    finally:
        M.ms_scan = orig
        cli._MS_CTX.clear()
    a = rows(A["ms"]["all"] / "y.anchors.tsv")
    b = rows(tmp_path / "o" / "y.anchors.tsv")
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        for c in cli.ANCHOR_COLS[:13]:
            assert ra[c] == rb[c], (c, ra[c], rb[c])


def test_component_p_equals_m_when_only_that_component_is_used():
    """P_<q> is the M combination restricted to q: recompute it for every anchor
    from the unit p-values with ms.wacat and compare."""
    A = F.analysis()
    import hapdc.scan as S
    ctx = {}
    orig = M.ms_scan

    def spy(sc, anc, **k):
        r = orig(sc, anc, **k)
        ctx.setdefault("calls", []).append((sc, anc, list(r["which"]), r))
        return r

    M.ms_scan = spy
    try:
        tmp = Path(A["root"]) / "spy"
        assert cli.main(["ms", str(A["prep"]), str(tmp), "0", "--jobs", "1"] + F.MS_OPTS) == 0
    finally:
        M.ms_scan = orig
        cli._MS_CTX.clear()
    n_checked = 0
    for sc, anc, which, r in ctx["calls"]:
        for row, i in enumerate(which):
            a, e, lds = anc[i]
            us = M.anchor_units(a, e, lds)
            res = sc.run(blocks=[(s, t) for _, s, t in us], verbose=False,
                         need={"A_joint", "SACAT", "CELL_F", "NADD_F", "OMNI", "MODEMAX"})
            for q in M.COMPONENTS:
                pq = [res["P"][q][k][:1] for k in range(len(us)) if res["V"][q][k]]
                sq = [us[k][0] for k in range(len(us)) if res["V"][q][k]]
                want = M.wacat(pq, sq)[0][0] if pq else 1.0
                assert abs(math.log(want) - math.log(r["P_COMP"][q][row])) < 1e-9, (q, want, r["P_COMP"][q][row])
            n_checked += 1
    assert n_checked >= 7


def test_merge_keeps_component_columns(tmp_path):
    A = F.analysis()
    out = tmp_path / "m.anchors.tsv"
    assert cli.main(["merge", str(out), str(A["ms"]["1"] / "y.anchors.tsv"), str(A["ms"]["2"] / "y.anchors.tsv")]) == 0
    m = {(r["first_marker"], r["last_marker"]): r for r in rows(out)}
    for ch in ("1", "2"):
        for r in rows(A["ms"][ch] / "y.anchors.tsv"):
            rm = m[(r["first_marker"], r["last_marker"])]
            for c in ["lead_component"] + COMP_COLS:
                assert rm[c] == r[c]
