"""hapdc 0.7.6: `dominance-merge` accepts the software's own untestable loci and
cross-checks every sidecar field its labels depend on, not just P."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

import fixture071 as F
from hapdc import cli, lrd as LR


def run(argv):
    try:
        return cli.main([str(x) for x in argv])
    finally:
        cli._MS_CTX.clear()


def rows(p):
    p = str(p)
    if not p.endswith(".tsv"):
        p += ".anchors.tsv"
    return list(csv.DictReader(open(p), delimiter="\t"))


def _loose_table(tmp_path):
    A = F.analysis()
    t, sj = F.copy_shard(A["ms"]["all"], tmp_path / "loose")
    s = json.loads(sj.read_text())
    R = rows(t)
    thr = min(sorted(float(r["P"]) for r in R)[-1] * 1.0001, 0.999)
    L = t.read_text().splitlines(); h = L[0].split("\t"); ip, isg = h.index("P"), h.index("sig_bonf")
    out = [L[0]]
    for ln in L[1:]:
        f = ln.split("\t"); f[isg] = str(int(float(f[ip]) < thr)); out.append("\t".join(f))
    t.write_text("\n".join(out) + "\n")
    import hashlib
    s.update(threshold_bonf=thr, anchors_sha256=hashlib.sha256(t.read_bytes()).hexdigest())
    sj.write_text(json.dumps(s, indent=1))
    return t


def _dom(tmp_path, tab, name, extra=()):
    A = F.analysis()
    d = tmp_path / name
    rc = run(["ms", A["prep"], d, 0, "--dominance", tab, "--dominance-boot", 20, "--dominance-gap", 0,
              *extra] + F.MS_OPTS)
    return rc, d / "y.dominance.tsv"


# --------------------------------------------------- 1 the software's own NaN locus
def _untestable_first_unit(monkeypatch):
    """Make the first haplotype unit of each `anchor_eval` call non-testable, exactly as
    the scan does when the product column lies in the additive span (lrd.py fit())."""
    orig = LR.Unit.fit
    seen = {"n": 0}

    def fit(self, y):
        seen["n"] += 1
        if seen["n"] == 1:
            out = {k: float("nan") for k in ("pDOM1", "theta", "astar", "P", "a", "d", "k", "k_plug")}
            # pA must be the smallest of the anchor so this unit becomes the primary
            out.update(pA=1e-12, nk=int(self.nk), df2=int(self.n - self.Q.shape[1]), dfa=self.dfa,
                       nfrac_copies=self.nfrac, lrd_testable=0,
                       lrd_reason="product column in span of additive model")
            return out, None
        return orig(self, y)

    monkeypatch.setattr(LR.Unit, "fit", fit)


def test_dominance_merge_accepts_the_scans_own_untestable_locus(tmp_path, monkeypatch):
    tab = _loose_table(tmp_path)
    _untestable_first_unit(monkeypatch)
    _, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"])
    _, c2 = _dom(tmp_path, tab, "c2", ["--chrom", "2"])
    T = list(csv.DictReader(open(c1), delimiter="\t"))
    js = json.loads(c1.with_name("y.dominance.json").read_text())
    un = [r for r in T if r["lrd_testable"] == "0"]
    assert un, "fixture did not produce an untestable locus"
    # the writer's representation: 'nan' in the table, null in the sidecar
    assert un[0]["pDOM1"].strip().lower() == "nan"
    ent = [x for x in js["raw_primary"] if str(x["locus"]) == un[0]["locus"]][0]
    assert ent["pDOM1"] is None and ent["lrd_testable"] in (0, "0")
    # 0.7.5 refused this pair; 0.7.6 merges it and reproduces every locus
    out = tmp_path / "mg" / "y"
    assert run(["dominance-merge", out, c1, c2]) == 0
    M = list(csv.DictReader(open(out.with_name("y.dominance.tsv")), delimiter="\t"))
    assert len(M) == 7
    assert all(str(r["reproduced"]).lower() in ("1", "true", "1.0") for r in M)
    mu = [r for r in M if str(r["locus"]) == un[0]["locus"]][0]
    # the untestable locus is reproduced but gets no q, no call and no label
    assert mu["q_DOM1"].strip().lower() in ("", "nan") and mu["nonadditive"] == "0" and mu["mode_resolved"] == ""
    mj = json.loads(out.with_name("y.dominance.json").read_text())
    assert mj["bh_n"] == sum(1 for r in M if r["lrd_testable"] == "1")
    assert mj["n_reproduced"] == 7 and mj["n_not_reproduced"] == 0


# ------------------------------------- 2 every field the labels read is cross-checked
@pytest.mark.parametrize("field", ["k", "k_lo", "k_hi", "boot_B", "k_boot_ok", "k_boot_frac_abs_gt5",
                                  "split_boot_agree"])
def test_dominance_merge_refuses_edited_label_fields(tmp_path, field):
    tab = _loose_table(tmp_path)
    _, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"])
    _, c2 = _dom(tmp_path, tab, "c2", ["--chrom", "2"])
    jp = c2.with_name("y.dominance.json")
    js = json.loads(jp.read_text())
    hit = [x for x in js["raw_primary"] if x.get(field) is not None]
    assert hit, "fixture has no %s to edit" % field
    hit[0][field] = float(hit[0][field]) + 0.75
    jp.write_text(json.dumps(js, indent=1))
    before = c2.read_bytes()
    with pytest.raises(SystemExit, match="disagrees"):
        run(["dominance-merge", tmp_path / "mg" / "y", c1, c2])
    assert c2.read_bytes() == before and not (tmp_path / "mg" / "y.dominance.tsv").exists()


def test_untouched_run_merges_and_labels_match_its_own_interval(tmp_path):
    tab = _loose_table(tmp_path)
    _, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"])
    _, c2 = _dom(tmp_path, tab, "c2", ["--chrom", "2"])
    assert run(["dominance-merge", tmp_path / "mg" / "y", c1, c2]) == 0
    M = list(csv.DictReader(open(tmp_path / "mg" / "y.dominance.tsv"), delimiter="\t"))
    assert M
    for r in M:
        if r["mode_resolved"].startswith("unresolved") or not r["mode_resolved"]:
            continue
        lo, hi = float(r["k_lo"]), float(r["k_hi"])
        assert LR.mode_label(lo) == LR.mode_label(hi) == r["mode_resolved"]


# ------------------------------------------------------------- 3 the missing-value forms
@pytest.mark.parametrize("cell,raw,ok", [
    ("nan", None, True), ("", None, True), ("NaN", None, True), (None, None, True),
    ("nan", 0.5, False), ("", 1e-3, False), ("0.709355", 0.7093550563130664, True),
    ("0.709355", 0.70, False), ("1", 1, True), ("1", 0.0, False),
    ("inf", None, True), ("", None, True), ("-inf", None, True),
])
def test_dm_same_missing_and_precision(cell, raw, ok):
    assert cli._dm_same(cell, raw) is ok


def test_row_object_reproduces_the_sidecar_labels(tmp_path):
    """The guard compares the labels implied by the row's printed cells with the sidecar's;
    identical values must give identical labels, and a category edge is what it catches."""
    tab = _loose_table(tmp_path)
    _, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"])
    T = list(csv.DictReader(open(c1), delimiter="\t"))
    js = json.loads(c1.with_name("y.dominance.json").read_text())
    ci = LR.COLS.index
    by = {str(x["locus"]): x for x in js["raw_primary"]}
    for rw in T:
        o = cli._dm_row_obj([rw[c] for c in LR.COLS], ci, LR)
        assert cli._dm_same(rw["pDOM1"], by[rw["locus"]]["pDOM1"])
        ref = by[rw["locus"]]
        if o["lrd_testable"] and np.isfinite(o["k"]):
            assert LR.mode_label(o["k"]) == LR.mode_label(ref["k"])
    # the edge the second guard exists for: 1.25 prints as '1.25000' from 1.2500001
    row = {"k": "1.25", "k_lo": "0.9", "k_hi": "1.25"}
    assert LR.mode_label(1.2500001) == "over-dominance-like" and LR.mode_label(float(row["k_hi"])) == "dominant-like"
