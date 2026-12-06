"""hapdc 0.7.4: second merge keeps a fixed family; report verifies tables and
refuses figure name clashes; dropped VCF markers do not enter the phase-set
check; per-chromosome LRD runs carry no partial-family BH calls and
dominance-merge applies one BH over all loci."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

import fixture071 as F
from hapdc import cli, io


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


def summ(prefix):
    prefix = Path(str(prefix).replace(".anchors.tsv", ""))
    return json.loads((prefix.parent / (prefix.name + ".summary.json")).read_text())


def shards(tmp_path, n_tests):
    A = F.analysis()
    out = []
    for ch in ("1", "2"):
        d = tmp_path / ("sh" + ch); d.mkdir()
        F.copy_shard(A["ms"][ch], d)
        sj = d / "y.summary.json"; s = json.loads(sj.read_text())
        s.update(n_tests_bonf=n_tests, n_tests_source="--n-tests", threshold_bonf=0.05 / n_tests)
        sj.write_text(json.dumps(s, indent=1))
        out.append(str(d / "y.anchors.tsv"))
    return out


# ------------------------------------------------------------- 1 second merge
@pytest.mark.parametrize("how", ["inherited", "explicit"])
def test_second_merge_keeps_the_fixed_family(tmp_path, how):
    N = 5000
    if how == "inherited":
        tabs = shards(tmp_path, N); extra = []
    else:
        A = F.analysis()
        tabs = [str(A["ms"]["1"] / "y.anchors.tsv"), str(A["ms"]["2"] / "y.anchors.tsv")]; extra = ["--n-tests", N]
    m1 = tmp_path / "m1"
    assert run(["merge", m1, *tabs, *extra]) == 0
    s1 = summ(m1)
    assert s1["n_tests_bonf"] == N and s1["n_sig"] == 0
    R = rows(m1)
    assert sum(float(r["P"]) < 0.05 / len(R) for r in R) == 1     # the anchor a row-count family would flip
    m2 = tmp_path / "m2"
    assert run(["merge", m2, str(m1) + ".anchors.tsv"]) == 0
    s2 = summ(m2)
    assert s2["n_tests_bonf"] == N and s2["n_tests_source"] == "inputs (fixed family)"
    assert abs(s2["threshold_bonf"] - 0.05 / N) < 1e-18 and s2["n_sig"] == 0
    assert all(r["sig_bonf"] == "0" for r in rows(m2))
    # a contradicting explicit family on the second merge is refused
    with pytest.raises(SystemExit, match="contradicts"):
        run(["merge", tmp_path / "m3", str(m1) + ".anchors.tsv", "--n-tests", 7])


def test_merge_of_unfixed_merges_still_recounts(tmp_path):
    A = F.analysis()
    m1 = tmp_path / "m1"
    assert run(["merge", m1, A["ms"]["1"] / "y.anchors.tsv", A["ms"]["2"] / "y.anchors.tsv"]) == 0
    m2 = tmp_path / "m2"
    assert run(["merge", m2, str(m1) + ".anchors.tsv"]) == 0
    assert summ(m2)["n_tests_source"] == "anchors merged" and summ(m2)["n_tests_bonf"] == len(rows(m2))


# ------------------------------------------------------------- 2 report
def test_report_refuses_figure_name_clash(tmp_path):
    A = F.analysis()
    t1 = A["ms"]["1"] / "y.anchors.tsv"; t2 = A["ms"]["2"] / "y.anchors.tsv"
    out = tmp_path / "rep"
    with pytest.raises(SystemExit, match="overwrite"):
        run(["report", t1, t2, "--out", out])
    assert not list(out.glob("*.svg"))
    assert run(["report", t1, "--out", tmp_path / "r1"]) == 0
    man = json.loads((tmp_path / "r1" / "report_manifest.json").read_text())
    f = man["figures"][0]
    assert f["anchors_sha256"] == summ(t1)["anchors_sha256"]
    assert f["manhattan_sha256"] == hashlib.sha256((tmp_path / "r1" / f["manhattan"]).read_bytes()).hexdigest()


def test_report_refuses_edited_table(tmp_path):
    A = F.analysis()
    t, _ = F.copy_shard(A["ms"]["all"], tmp_path / "e")
    L = t.read_text().splitlines()
    ip = L[0].split("\t").index("P")
    f = L[1].split("\t"); f[ip] = "1e-30"; L[1] = "\t".join(f)
    t.write_text("\n".join(L) + "\n")
    with pytest.raises(SystemExit, match="SHA-256"):
        run(["report", t, "--out", tmp_path / "rep"])
    assert not (tmp_path / "rep").exists() or not list((tmp_path / "rep").glob("*.svg"))


# ------------------------------------------------------------- 3 VCF phase sets
def _vcf(path, recs):
    path.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\tc\n"
                    + "".join("1\t%d\tm%d\tA\tC\t.\tPASS\t.\tGT:PS\t%s\n" % (100 * (i + 1), i, "\t".join(g))
                              for i, g in enumerate(recs)))
    return path


def test_dropped_marker_does_not_enter_phase_set_check(tmp_path):
    good = [["0|1:200", "1|1:.", "0|0:."], ["1|0:200", "0|1:200", "0|0:."], ["0|1:200", "0|0:.", "1|1:."]]
    # dropped for a missing call in sample c, but sample a is heterozygous with PS 100 before it
    dropped = ["0|1:100", "0|1:100", ".|.:."]
    v_ok = _vcf(tmp_path / "ok.vcf", good)
    v_bad = _vcf(tmp_path / "bad.vcf", [dropped] + good)
    r_ok = io.read_vcf(str(v_ok)); r_bad = io.read_vcf(str(v_bad))
    import numpy as np
    assert np.array_equal(np.asarray(r_ok[0]), np.asarray(r_bad[0]))
    # a kept marker with a second phase set is still refused
    with pytest.raises(io.InputError, match="more than one phase set"):
        io.read_vcf(str(_vcf(tmp_path / "two.vcf", good + [["0|1:300", "0|1:200", "0|0:."]])))


# ------------------------------------------------------------- 4 LRD joint BH
def _loose_table(tmp_path):
    """Copy of the genome-wide table whose summary threshold is loose enough to
    give loci on both chromosomes (P values untouched; sig_bonf and SHA-256 kept
    consistent, as a genuine table with that family would be)."""
    A = F.analysis()
    t, sj = F.copy_shard(A["ms"]["all"], tmp_path / "loose")
    s = json.loads(sj.read_text())
    R = rows(t)
    thr = sorted(float(r["P"]) for r in R)[-1] * 1.0001
    thr = min(thr, 0.999)
    L = t.read_text().splitlines(); h = L[0].split("\t"); ip, isg = h.index("P"), h.index("sig_bonf")
    out = [L[0]]
    for ln in L[1:]:
        f = ln.split("\t"); f[isg] = str(int(float(f[ip]) < thr)); out.append("\t".join(f))
    t.write_text("\n".join(out) + "\n")
    s.update(threshold_bonf=thr, anchors_sha256=hashlib.sha256(t.read_bytes()).hexdigest())
    sj.write_text(json.dumps(s, indent=1))
    chroms = {r["chrom"] for r in rows(t) if float(r["P"]) < thr}
    assert chroms == {"1", "2"}, chroms
    return t


def _dom(tmp_path, tab, name, extra=()):
    A = F.analysis()
    d = tmp_path / name
    rc = run(["ms", A["prep"], d, 0, "--dominance", tab, "--dominance-boot", 20, "--dominance-gap", 0,
              *extra] + F.MS_OPTS)
    return rc, d / "y.dominance.tsv"


def test_per_chromosome_lrd_runs_merge_to_the_joint_bh(tmp_path):
    tab = _loose_table(tmp_path)
    rc, full = _dom(tmp_path, tab, "full"); assert rc == 0
    rc, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"]); assert rc == 0
    rc, c2 = _dom(tmp_path, tab, "c2", ["--chrom", "2"]); assert rc == 0
    RF = rows(full)
    assert all(r["bh_scope"] == "all loci of the anchor table" for r in RF)
    assert int(RF[0]["bh_n"]) == sum(r["lrd_testable"] == "1" for r in RF) >= 2
    # partial runs: no q-value, call or mode
    for c in (c1, c2):
        for r in rows(c):
            assert r["bh_scope"].startswith("partial") and r["q_DOM1"] == "" and r["nonadditive"] == ""
            assert r["mode_resolved"] == ""
        assert json.loads(c.with_name("y.dominance.json").read_text())["n_nonadditive"] is None
    mg = tmp_path / "mg" / "y"
    assert run(["dominance-merge", mg, c2, c1]) == 0
    RM = rows(str(mg) + ".dominance.tsv")
    key = lambda r: (r["chrom"], r["locus"])
    assert [key(r) for r in RM] == [key(r) for r in RF]
    for a, b in zip(RM, RF):
        for col in ("pDOM1", "q_DOM1", "nonadditive", "k_stable", "mode_point_estimate", "mode_resolved",
                    "bh_n", "bh_scope", "k", "k_lo", "k_hi"):
            assert a[col] == b[col], (col, a[col], b[col])
    js = json.loads((tmp_path / "mg" / "y.dominance.json").read_text())
    assert js["bh_n"] == int(RF[0]["bh_n"]) and js["n_loci"] == js["n_loci_in_table"]


def test_bh_over_a_subset_differs_from_the_joint_bh():
    """Reviewer's case: one P_DOM1 = 0.03 gets q = 0.03 alone but a larger q in
    the full family; dominance-merge must use the full family."""
    from hapdc import lrd
    import numpy as np
    full = lrd.bh(np.array([0.03, 0.5]))
    alone = lrd.bh(np.array([0.03]))
    assert alone[0] == pytest.approx(0.03) and full[0] == pytest.approx(0.06)


def test_dominance_merge_refusals(tmp_path):
    tab = _loose_table(tmp_path)
    _, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"])
    _, c2 = _dom(tmp_path, tab, "c2", ["--chrom", "2"])
    with pytest.raises(SystemExit, match="cover"):
        run(["dominance-merge", tmp_path / "x" / "y", c1])
    with pytest.raises(SystemExit, match="in both"):
        run(["dominance-merge", tmp_path / "x" / "y", c1, c1])
    L = c2.read_text().splitlines(); L[1] = L[1].replace("\t1\t", "\t0\t", 1); c2.write_text("\n".join(L) + "\n")
    with pytest.raises(SystemExit, match="SHA-256"):
        run(["dominance-merge", tmp_path / "x" / "y", c1, c2])
    _, cb = _dom(tmp_path, tab, "cb", ["--chrom", "2", "--dominance-fdr", "0.1"])
    with pytest.raises(SystemExit, match="differ in fdr"):
        run(["dominance-merge", tmp_path / "x" / "y", c1, cb])
