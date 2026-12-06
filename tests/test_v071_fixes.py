"""Regression tests for the 0.7.1 fixes (FIXLOG F1-F17). Every test runs the
real command line on genuine `ms` output (fixture071) and checks observable
results: exit status, files, summary fields and refusal messages."""
import csv
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hapdc import cli, io, lrd  # noqa: E402
import fixture071 as F  # noqa: E402


def rows(p):
    return list(csv.DictReader(open(p), delimiter="\t"))


def summ(p):
    return json.loads(Path(p).read_text())


def run(argv):
    try:
        return cli.main([str(x) for x in argv])
    finally:
        cli._MS_CTX.clear()


# ---------------------------------------------------------------- F1 statistic M only
def test_ms_writes_only_statistic_m(tmp_path):
    A = F.analysis()
    t = A["ms"]["all"] / "y.anchors.tsv"
    assert list(rows(t)[0]) == list(cli.ANCHOR_COLS)
    s = summ(A["ms"]["all"] / "y.summary.json")
    assert s["statistic"] == "M" and s["hapdc_version"] == cli._version() and "fingerprint" in s
    # no second detection statistic (0.7.2 component columns are descriptive)
    assert not any(k in ("P_D", "P_M", "P_L", "P_LM", "P_LD", "P_X", "P_Y") or k.startswith("sig_bonf_")
                   for k in rows(t)[0])


@pytest.mark.parametrize("v", ["D", "M,D", "L", "LM", "X"])
def test_other_statistics_are_refused(tmp_path, v):
    A = F.analysis()
    with pytest.raises(SystemExit, match="only the anchor statistic M"):
        run(["ms", A["prep"], tmp_path / "o", 0, "--variants", v])


def test_dominance_stat_other_than_m_is_refused(tmp_path):
    A = F.analysis()
    with pytest.raises(SystemExit, match="anchor statistic M only"):
        run(["ms", A["prep"], tmp_path / "o", 0, "--dominance", A["ms"]["all"] / "y.anchors.tsv",
             "--dominance-stat", "D"] + F.MS_OPTS)


def test_scan_subcommand_removed():
    with pytest.raises(SystemExit):
        cli.main(["scan", "--help"])


# ---------------------------------------------------------------- F2 thresholds
@pytest.mark.parametrize("nt", ["0", "-5", "3"])
def test_ms_n_tests_must_cover_scanned_anchors(tmp_path, nt):
    A = F.analysis()           # 7 anchors genome-wide
    with pytest.raises(SystemExit, match="n-tests"):
        run(["ms", A["prep"], tmp_path / "o", 0, "--n-tests", nt] + F.MS_OPTS)
    assert not (tmp_path / "o" / "y.anchors.tsv").exists()


def test_ms_n_tests_genome_wide_on_one_chromosome(tmp_path):
    A = F.analysis()
    assert run(["ms", A["prep"], tmp_path / "o", 0, "--chrom", "1", "--n-tests", 7] + F.MS_OPTS) == 0
    s = summ(tmp_path / "o" / "y.summary.json")
    assert s["n_tests_bonf"] == 7 and s["threshold_bonf"] == pytest.approx(0.05 / 7)
    assert s["n_tests_source"] == "--n-tests"


@pytest.mark.parametrize("alpha", ["0", "1", "-0.1", "2", "nan"])
def test_merge_alpha_must_lie_in_unit_interval(tmp_path, alpha):
    A = F.analysis()
    with pytest.raises(SystemExit, match="alpha"):
        run(["merge", tmp_path / "m.anchors.tsv", A["ms"]["1"] / "y.anchors.tsv", A["ms"]["2"] / "y.anchors.tsv",
             "--alpha", alpha])
    assert not (tmp_path / "m.anchors.tsv").exists()


def test_merge_n_tests_below_merged_rows_refused(tmp_path):
    A = F.analysis()
    with pytest.raises(SystemExit, match="smaller than the 7 merged"):
        run(["merge", tmp_path / "m.anchors.tsv", A["ms"]["1"] / "y.anchors.tsv", A["ms"]["2"] / "y.anchors.tsv",
             "--n-tests", 6])


# ---------------------------------------------------------------- F6 merge = whole-genome ms
def test_merge_of_chromosome_shards_equals_whole_genome_scan(tmp_path):
    A = F.analysis()
    out = tmp_path / "m.anchors.tsv"
    assert run(["merge", out, A["ms"]["1"] / "y.anchors.tsv", A["ms"]["2"] / "y.anchors.tsv",
                "--expect-chroms", "1,2"]) == 0
    m, w = rows(out), rows(A["ms"]["all"] / "y.anchors.tsv")
    assert [r["P"] for r in m] == [r["P"] for r in w]
    assert [r["sig_bonf"] for r in m] == [r["sig_bonf"] for r in w]
    sm, sw = summ(tmp_path / "m.summary.json"), summ(A["ms"]["all"] / "y.summary.json")
    assert sm["threshold_bonf"] == sw["threshold_bonf"] and sm["n_sig"] == sw["n_sig"] >= 1
    assert sm["statistic"] == "M" and sm["fingerprint"]["options"] == sw["fingerprint"]["options"]
    assert [s_["n_anchors"] for s_ in sm["shards"]] == [len(rows(A["ms"][c] / "y.anchors.tsv")) for c in ("1", "2")]


def test_merge_refuses_shards_with_different_transform(tmp_path):
    A = F.analysis()
    d = tmp_path / "chr2_none"
    assert run(["ms", A["prep"], d, 0, "--chrom", "2", "--transform", "none"] + F.MS_OPTS) == 0
    with pytest.raises(SystemExit, match="different analyses.*options.transform"):
        run(["merge", tmp_path / "m.anchors.tsv", A["ms"]["1"] / "y.anchors.tsv", d / "y.anchors.tsv"])
    assert not (tmp_path / "m.anchors.tsv").exists()


def test_merge_refuses_shards_of_another_phenotype(tmp_path):
    A = F.analysis()
    d = tmp_path / "chr2_z"
    assert run(["ms", A["prep"], d, 1, "--chrom", "2"] + F.MS_OPTS) == 0
    with pytest.raises(SystemExit, match="trait_values_sha256"):
        run(["merge", tmp_path / "m.anchors.tsv", A["ms"]["1"] / "y.anchors.tsv", d / "z.anchors.tsv"])


def test_merge_expect_chroms_detects_missing_shard(tmp_path):
    A = F.analysis()
    with pytest.raises(SystemExit, match="missing \\['2'\\]"):
        run(["merge", tmp_path / "m.anchors.tsv", A["ms"]["1"] / "y.anchors.tsv", "--expect-chroms", "1,2"])


def test_merge_same_shard_twice_refused(tmp_path):
    A = F.analysis()
    t2, _ = F.copy_shard(A["ms"]["1"], tmp_path / "copy")
    with pytest.raises(SystemExit, match="same anchor appears"):
        run(["merge", tmp_path / "m.anchors.tsv", A["ms"]["1"] / "y.anchors.tsv", t2])


def test_merge_refuses_table_without_or_with_old_summary(tmp_path):
    A = F.analysis()
    t, s = F.copy_shard(A["ms"]["1"], tmp_path / "a")
    s.unlink()
    with pytest.raises(SystemExit, match="has no summary"):
        run(["merge", tmp_path / "m.anchors.tsv", t])
    t, s = F.copy_shard(A["ms"]["1"], tmp_path / "b")
    j = summ(s); j.pop("fingerprint"); s.write_text(json.dumps(j))
    with pytest.raises(SystemExit, match="not written by hapdc >= 0.7.1"):
        run(["merge", tmp_path / "m.anchors.tsv", t])


def test_merge_failed_shard_preserves_existing_outputs(tmp_path):
    A = F.analysis()
    t, s = F.copy_shard(A["ms"]["1"], tmp_path / "a")
    j = summ(s); j["status"] = "FAILED"; j["reason"] = "known failure"; s.write_text(json.dumps(j))
    out, sm = tmp_path / "merged.anchors.tsv", tmp_path / "merged.summary.json"
    out.write_bytes(b"OLD RESULT\n"); sm.write_bytes(b"{}\n")
    with pytest.raises(SystemExit, match="FAILED"):
        run(["merge", out, t])
    assert out.read_bytes() == b"OLD RESULT\n" and sm.read_bytes() == b"{}\n"


@pytest.mark.parametrize("p", ["-0.1", "1.01", "nan", "inf", "0"])
def test_merge_invalid_p_never_mutates_output(tmp_path, p):
    A = F.analysis()
    t, _ = F.copy_shard(A["ms"]["1"], tmp_path / "a")
    lines = t.read_text().splitlines()
    f = lines[1].split("\t"); f[4] = p; lines[1] = "\t".join(f)
    t.write_text("\n".join(lines) + "\n")
    out, sm = tmp_path / "m.anchors.tsv", tmp_path / "m.summary.json"
    out.write_bytes(b"OLD"); sm.write_bytes(b"OLD SUMMARY")
    with pytest.raises(SystemExit):
        run(["merge", out, t])
    assert out.read_bytes() == b"OLD" and sm.read_bytes() == b"OLD SUMMARY"


def test_merge_refuses_overwriting_input(tmp_path):
    A = F.analysis()
    t, s = F.copy_shard(A["ms"]["1"], tmp_path / "a")
    before = (t.read_bytes(), s.read_bytes())
    with pytest.raises(SystemExit, match="input table or summary"):
        run(["merge", t, t])
    assert (t.read_bytes(), s.read_bytes()) == before


def test_merge_stages_both_files_before_replacing_either(tmp_path):
    import tempfile
    A = F.analysis()
    out, sm = tmp_path / "m.anchors.tsv", tmp_path / "m.summary.json"
    out.write_bytes(b"OLD"); sm.write_bytes(b"OLD SUMMARY")
    original = tempfile.NamedTemporaryFile
    calls = []

    def fail_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("simulated full disk")
        return original(*args, **kwargs)
    with patch.object(tempfile, "NamedTemporaryFile", side_effect=fail_second):
        with pytest.raises(OSError, match="simulated full disk"):
            run(["merge", out, A["ms"]["1"] / "y.anchors.tsv", A["ms"]["2"] / "y.anchors.tsv"])
    assert out.read_bytes() == b"OLD" and sm.read_bytes() == b"OLD SUMMARY"


# ---------------------------------------------------------------- F17 / L06 / LRD_flag dominance input
def test_dominance_on_own_table_reproduces_lead(tmp_path):
    A = F.analysis()
    assert run(["ms", A["prep"], tmp_path / "d", 0, "--dominance", A["ms"]["all"] / "y.anchors.tsv",
                "--dominance-boot", 20] + F.MS_OPTS) == 0
    dt = list((tmp_path / "d").glob("*dominance*.tsv"))
    assert len(dt) == 1
    r = rows(dt[0])
    assert len(r) >= 1 and all(x["reproduced"] == "True" for x in r)
    assert "lead_PD" not in r[0]


def test_dominance_on_merged_table(tmp_path):
    A = F.analysis()
    out = tmp_path / "m.anchors.tsv"
    assert run(["merge", out, A["ms"]["1"] / "y.anchors.tsv", A["ms"]["2"] / "y.anchors.tsv"]) == 0
    assert run(["ms", A["prep"], tmp_path / "d", 0, "--dominance", out, "--dominance-boot", 20] + F.MS_OPTS) == 0
    r = rows(list((tmp_path / "d").glob("*dominance*.tsv"))[0])
    assert all(x["reproduced"] == "True" for x in r)


def test_dominance_refuses_table_of_negated_phenotype(tmp_path):
    """L06: the anchor table of -y used to be accepted for y and reported as reproduced."""
    A = F.analysis()
    ph = tmp_path / "neg.tsv"
    lines = Path(A["ph"]).read_text().splitlines()
    out = [lines[0]]
    for ln in lines[1:]:
        f = ln.split("\t"); f[2] = "%.6f" % (-float(f[2])); out.append("\t".join(f))
    ph.write_text("\n".join(out) + "\n")
    prep2 = tmp_path / "prep_neg"
    assert run(["prep", A["vcf"], "auto", ph, prep2, "--grm-thin", 1]) == 0
    assert run(["ms", prep2, tmp_path / "neg", 0] + F.MS_OPTS) == 0
    with pytest.raises(SystemExit, match="different analysis"):
        run(["ms", A["prep"], tmp_path / "d", 0, "--dominance", tmp_path / "neg" / "y.anchors.tsv"] + F.MS_OPTS)


def test_dominance_refuses_table_scanned_with_other_options(tmp_path):
    A = F.analysis()
    with pytest.raises(SystemExit, match="options.anchor_min"):
        run(["ms", A["prep"], tmp_path / "d", 0, "--dominance", A["ms"]["all"] / "y.anchors.tsv",
             "--anchor-min", "8"])


def test_dominance_refuses_edited_significance_flag(tmp_path):
    """LRD_flag: a hand-edited sig_bonf used to define the loci."""
    A = F.analysis()
    t, s = F.copy_shard(A["ms"]["all"], tmp_path / "e")
    lines = t.read_text().splitlines()
    j = next(i for i, ln in enumerate(lines[1:], 1) if ln.split("\t")[9] == "0")
    f = lines[j].split("\t"); f[9] = "1"; lines[j] = "\t".join(f)
    t.write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit, match="SHA-256|sig_bonf inconsistent"):
        run(["ms", A["prep"], tmp_path / "d", 0, "--dominance", t] + F.MS_OPTS)


def test_select_loci_uses_marker_indices_and_summary_threshold(tmp_path):
    A = F.analysis()
    loci, sm = lrd.select_loci(str(A["ms"]["all"] / "y.anchors.tsv"), 0)
    w = [r for r in rows(A["ms"]["all"] / "y.anchors.tsv") if float(r["P"]) < sm["threshold_bonf"]]
    assert len(loci) == len(w) >= 1
    assert {(L["lead_first"], L["lead_last"]) for L in loci} == {(int(r["first_marker"]), int(r["last_marker"])) for r in w}


# ---------------------------------------------------------------- H15 / H16 / H17 / H18
def test_scan_without_testable_anchor_is_failed(tmp_path):
    """H15: two identical markers whose dosage is a covariate: no marker or
    haplotype unit varies after the fixed effects. 0.7.0 wrote P = 1 and
    'completed'."""
    rng = np.random.default_rng(2)
    n = 60
    hap = rng.binomial(1, .4, 2 * n)
    h = np.column_stack([hap, hap])
    ids = ["s%d" % i for i in range(n)]
    F.write_vcf(tmp_path / "g.vcf", h, ["1", "1"], ids)
    dose = hap[0::2] + hap[1::2]
    (tmp_path / "ph.tsv").write_text("FID\tIID\ty\n" + "".join("%s\t%s\t%.5f\n" % (i, i, x)
                                                          for i, x in zip(ids, rng.normal(size=n))))
    # dosage and heterozygote indicator as covariates: additive and dominance
    # contrasts of the only haplotype pair are both absorbed by the fixed effects
    (tmp_path / "cv.tsv").write_text("FID\tIID\tdose\thet\n" + "".join("%s\t%s\t%d\t%d\n" % (i, i, d, int(d == 1))
                                                                     for i, d in zip(ids, dose)))
    assert run(["prep", tmp_path / "g.vcf", "auto", tmp_path / "ph.tsv", tmp_path / "prep", "--grm-thin", 1]) == 0
    rc = run(["ms", tmp_path / "prep", tmp_path / "o", 0, "--covar", tmp_path / "cv.tsv", "--anchor-min", 1])
    assert rc == cli.EXIT_FAILED
    s = summ(tmp_path / "o" / "ph.summary.json")
    assert s["status"] == "FAILED" and "has a testable unit" in s["reason"]
    assert not (tmp_path / "o" / "ph.anchors.tsv").exists()


def test_phenotype_explained_by_covariates_is_failed(tmp_path):
    A = F.analysis()
    cv = tmp_path / "cv.tsv"
    lines = Path(A["ph"]).read_text().splitlines()
    cv.write_text("FID\tIID\tc\n" + "".join("%s\t%s\t%s\n" % tuple(ln.split("\t")[:3]) for ln in lines[1:]))
    rc = run(["ms", A["prep"], tmp_path / "o", 0, "--covar", cv, "--transform", "none"] + F.MS_OPTS)
    assert rc == cli.EXIT_FAILED
    assert "explain the phenotype completely" in summ(tmp_path / "o" / "y.summary.json")["reason"]


def test_identical_a_and_d_kernels_refused(tmp_path):
    A = F.analysis()
    from hapdc import kernels as KR
    real = KR.from_sums

    def same(*a, **k):
        KA, KD = real(*a, **k)
        return KA, KA.copy()
    import contextlib
    import io as _io
    err = _io.StringIO()
    with patch.object(KR, "from_sums", side_effect=same), contextlib.redirect_stderr(err):
        rc = run(["ms", A["prep"], tmp_path / "o", 0, "--kernel", "AD"] + F.MS_OPTS)
    assert rc == 1 and "indistinguishable from the additive kernel" in err.getvalue()
    assert not (tmp_path / "o" / "y.anchors.tsv").exists()


def test_duplicate_positions_have_distinct_anchor_identity(tmp_path):
    """H18: two single-marker anchors at one bp position; merge and --dominance
    used to fail with a duplicate / '2 matches' error."""
    rng = np.random.default_rng(5)
    n = 120
    h = rng.binomial(1, .4, (2 * n, 12))
    ids = ["s%d" % i for i in range(n)]
    v = tmp_path / "g.vcf"
    with v.open("w") as f:
        f.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ids) + "\n")
        for j in range(12):
            pos = 100 if j in (3, 4) else 1000 * (j + 1)
            f.write("1\t%d\tm%d\tA\tC\t.\tPASS\t.\tGT\t" % (pos, j)
                    + "\t".join("%d|%d" % (h[2 * i, j], h[2 * i + 1, j]) for i in range(n)) + "\n")
    y = 2.0 * (h[0::2, 3] + h[1::2, 3]) + rng.normal(size=n)
    ph = tmp_path / "ph.tsv"
    ph.write_text("FID\tIID\ty\n" + "".join("%s\t%s\t%.6f\n" % (i, i, a) for i, a in zip(ids, y)))
    prep = tmp_path / "prep"
    assert run(["prep", v, "auto", ph, prep, "--grm-thin", 1]) == 0
    opts = ["--anchor-min", "1", "--ld-dmin", "0.99"]
    assert run(["ms", prep, tmp_path / "o", 0] + opts) == 0
    t = tmp_path / "o" / "ph.anchors.tsv"
    r = rows(t)
    keys = [(x["first_marker"], x["last_marker"]) for x in r]
    assert len(set(keys)) == len(keys)
    assert run(["merge", tmp_path / "m.anchors.tsv", t]) == 0
    assert run(["ms", prep, tmp_path / "d", 0, "--dominance", t, "--dominance-boot", 10] + opts) == 0
    d = rows(list((tmp_path / "d").glob("*dominance*.tsv"))[0])
    assert d and all(x.get("error", "") == "" for x in d) and all(x["reproduced"] == "True" for x in d)


def test_zero_p_is_floored_and_never_divides_by_zero():
    t = float(np.finfo(float).tiny)
    assert cli._pfloor(0.0) == t and cli._pfloor(0.3) == 0.3
    assert np.isfinite(lrd._logratio(0.0, 0.0)) and lrd._logratio(0.0, 0.0) == 0.0


# ---------------------------------------------------------------- F7-F10 options, report
def test_chr_prefix_alias_in_data_refused(tmp_path):
    rng = np.random.default_rng(3)
    n = 40
    h = rng.binomial(1, .4, (2 * n, 8))
    v = tmp_path / "g.vcf"
    F.write_vcf(v, h, ["1"] * 4 + ["chr1"] * 4, ["s%d" % i for i in range(n)])
    ph = tmp_path / "ph.tsv"
    ph.write_text("FID\tIID\ty\n" + "".join("s%d\ts%d\t%.4f\n" % (i, i, x) for i, x in enumerate(rng.normal(size=n))))
    prep = tmp_path / "prep"
    assert run(["prep", v, "auto", ph, prep, "--grm-thin", 1]) == 0
    with pytest.raises(SystemExit, match="differ only by a 'chr' prefix"):
        run(["ms", prep, tmp_path / "o", 0, "--anchor-min", 2])


@pytest.mark.parametrize("opt,val", [("--chunk", 0), ("--anchor-min", 0), ("--minc", 0), ("--kernel-thin", 0),
                                     ("--minf", 0), ("--minf", 0.5)])
def test_ms_option_ranges(tmp_path, opt, val):
    A = F.analysis()
    with pytest.raises(SystemExit, match=opt):
        run(["ms", A["prep"], tmp_path / "o", 0, opt, val])


@pytest.mark.parametrize("opt,val", [("--grm-thin", 0), ("--nmax", 0)])
def test_prep_option_ranges(tmp_path, opt, val):
    A = F.analysis()
    with pytest.raises(SystemExit, match=opt):
        run(["prep", A["vcf"], "auto", A["ph"], tmp_path / "p", opt, val])


def test_report_uses_summary_threshold(tmp_path):
    A = F.analysis()
    assert run(["ms", A["prep"], tmp_path / "c1", 0, "--chrom", "1", "--n-tests", 7] + F.MS_OPTS) == 0
    assert run(["report", tmp_path / "c1" / "y.anchors.tsv", "--out", tmp_path / "rep"]) == 0
    svg = (tmp_path / "rep" / "manhattan_y.svg").read_text()
    assert (tmp_path / "rep" / "qq_y.svg").exists()
    thr = summ(tmp_path / "c1" / "y.summary.json")["threshold_bonf"]
    assert thr == pytest.approx(0.05 / 7)
    assert "stroke-dasharray" in svg


def test_report_refuses_non_ms_input(tmp_path):
    p = tmp_path / "x.anchors.tsv"; p.write_text("a\tb\n1\t2\n")
    with pytest.raises(SystemExit, match="has no summary"):
        run(["report", p, "--out", tmp_path / "r"])


def test_summary_records_fingerprint_inputs(tmp_path):
    A = F.analysis()
    s = summ(A["ms"]["1"] / "y.summary.json")
    fp = s["fingerprint"]
    assert set(fp["prep_md5"]) == set(cli.PREP_FILES)
    assert fp["options"]["anchor_min"] == 6 and fp["statistic"] == "M"
    assert s["chromosomes"] == ["1"] and s["alpha"] == 0.05


def test_edited_table_refused_by_merge_and_dominance(tmp_path):
    """A table whose P column was edited after `hapdc ms` (keeping its summary)
    is refused by merge and by --dominance (summary records anchors_sha256)."""
    A = F.analysis()
    t, s = F.copy_shard(A["ms"]["all"], tmp_path / "e")
    L = t.read_text().splitlines()
    r = L[1].split("\t"); r[4] = "1e-30"; L[1] = "\t".join(r)
    with open(t, "w", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    with pytest.raises(SystemExit, match="SHA-256"):
        run(["merge", tmp_path / "m", t])
    with pytest.raises(SystemExit, match="SHA-256"):
        run(["ms", A["prep"], tmp_path / "o", 0, "--dominance", t, "--dominance-boot", 20] + F.MS_OPTS)
    assert summ(s)["anchors_sha256"]


def test_merge_refuses_overwriting_input_sidecar(tmp_path):
    """Output stem 'y' next to input y.tsv: the output summary would be the
    input's summary; refused, nothing touched."""
    A = F.analysis()
    t, s = F.copy_shard(A["ms"]["1"], tmp_path)
    t2 = tmp_path / "y.tsv"; t2.write_bytes(t.read_bytes())
    before = (t.read_bytes(), s.read_bytes())
    with pytest.raises(SystemExit, match="input table or summary"):
        run(["merge", tmp_path / "y", t2])
    assert (t.read_bytes(), s.read_bytes()) == before
