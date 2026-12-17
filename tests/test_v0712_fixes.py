"""Regression tests for the 0.7.12 fixes.

H19: the dominance share is decided by a rank/geometry test on the two kernels,
     not by an off-diagonal correlation that goes numerically quiet when the
     kernels coincide (a one-marker panel used to print rho=1.000).
H20: `ms` validates the trait index instead of raising a numpy IndexError, and a
     negative index no longer silently selects the last column.
H21: VCF records without an ID that share a position get unique marker names.
"""
import contextlib
import re
import io as _io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hapdc import cli, kernels as KR  # noqa: E402
import fixture071 as F  # noqa: E402


def run(argv):
    try:
        return cli.main([str(x) for x in argv])
    finally:
        cli._MS_CTX.clear()


def run_capture(argv):
    out, err = _io.StringIO(), _io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = run(argv)
    return rc, out.getvalue(), err.getvalue()


def kernel_pair(m, n=60, seed=0):
    """(K_A, K_D, markers) for a panel of `m` phased markers on n individuals."""
    rng = np.random.default_rng(seed)
    H = rng.binomial(1, 0.35, (2 * n, m)).astype(np.int8)
    cols = np.arange(m)
    a, mm, d, dd = KR._contrib(H, cols, 1, 0.01)
    KA, KD = KR.from_sums(a, mm, d, dd)
    return KA, KD, mm


# ------------------------------------------------- harden the H17 guard (rank based)
def test_identifiability_rejects_kernels_that_coincide():
    KA, KD, m = kernel_pair(12)
    assert m == 12
    same = KR.identifiability(KA, KA.copy())
    scaled = KR.identifiability(KA, 3.0 * KA)
    jittered = KR.identifiability(KA, KA + 1.0e-15 * np.eye(KA.shape[0]))
    for r in (same, scaled, jittered):
        assert not r["ok"], r
        assert "indistinguishable from the additive kernel" in r["reason"]
    assert same["cos"] == pytest.approx(1.0, abs=1e-9)


def test_identifiability_rejects_a_single_direction_kernel():
    KA, KD, m = kernel_pair(1)
    r = KR.identifiability(KA, KD)
    assert m == 1
    assert not r["ok"]
    assert r["rank_a"] == 1 and r["rank_d"] == 1
    assert "one direction" in r["reason"] or "rank" in r["reason"]


def test_identifiability_accepts_a_genuine_dominance_kernel():
    KA, KD, m = kernel_pair(12)
    r = KR.identifiability(KA, KD)
    assert r["ok"], r
    assert r["rank_a"] >= 12 and r["rank_d"] >= 10
    assert r["resid"] > 0.05


def test_single_marker_ad_panel_is_refused(tmp_path):
    A = F.analysis()
    rc, out, err = run_capture(["ms", A["prep"], tmp_path / "o", 0, "--kernel", "AD",
                               "--kernel-thin", "61", "--jobs", "1"] + F.MS_OPTS)
    assert rc == 1, (out, err)
    assert "not identifiable" in err
    assert "rank" in err
    assert "dominance share rho" not in out
    assert not (tmp_path / "o" / "y.anchors.tsv").exists()


def test_full_panel_ad_kernel_still_runs(tmp_path):
    """0.7.13: this panel's trait has no dominance signal, so the profile
    likelihood is flat and rho is reported as not estimated. 0.7.12 asserted a
    bare "dominance share rho=" here on the assumption that 60 markers give the
    profile curvature; measured, the likelihood ratio at the optimum is 0.00, so
    the point estimate it printed was the grid argmin with nothing behind it.
    The estimated branch is covered in test_v0713_fixes.py, on a phenotype that
    carries dominance variance."""
    A = F.analysis()
    rc, out, err = run_capture(["ms", A["prep"], tmp_path / "o", 0, "--kernel", "AD",
                                "--jobs", "1"] + F.MS_OPTS)
    assert rc == 0, (out, err)
    assert "null kernel AD: 60 markers" in out
    assert "dominance share rho=NA" in out
    assert "profile likelihood is flat over [0, 1]" in out
    assert re.search(r"95% profile-likelihood interval \[0\.0+, 1\.0+\]", out), out
    assert (tmp_path / "o" / "y.anchors.tsv").exists()


def test_flat_profile_rho_is_flagged(tmp_path):
    """Two markers pass the identifiability test but the profile is flat: the
    printed rho is a boundary value, and 0.7.11 reported rho=1.000 (LRT 0.00)
    with nothing to say it was not estimated."""
    A = F.analysis()
    rc, out, err = run_capture(["ms", A["prep"], tmp_path / "o", 0, "--kernel", "AD",
                                "--kernel-thin", "31", "--jobs", "1"] + F.MS_OPTS)
    assert rc == 0, (out, err)
    assert "null kernel AD: 2 markers" in out, out
    assert "dominance share rho=" in out
    assert "profile likelihood is flat over [0, 1]" in out, out


# ------------------------------------------------------- trait index validation
@pytest.mark.parametrize("trait", [2, 5, -1])
def test_trait_index_out_of_range_is_refused(tmp_path, trait):
    A = F.analysis()
    dst = tmp_path / ("o%d" % trait)
    with pytest.raises(SystemExit, match="out of range"):
        run(["ms", A["prep"], dst, trait, "--jobs", "1"] + F.MS_OPTS)
    assert not (dst / "y.anchors.tsv").exists()


def test_valid_trait_index_still_scans(tmp_path):
    A = F.analysis()
    rc = run(["ms", A["prep"], tmp_path / "o", 1, "--jobs", "1"] + F.MS_OPTS)
    assert rc == 0
    assert (tmp_path / "o" / "z.anchors.tsv").exists()


# ------------------------------------------------------------ unique marker names
def _dot_id_vcf(root, n=40, m=8, seed=4):
    rng = np.random.default_rng(seed)
    h = rng.binomial(1, 0.4, (2 * n, m))
    ids = ["s%d" % i for i in range(n)]
    vcf = Path(root) / "g.vcf"
    with vcf.open("w") as f:
        f.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
                + "\t".join(ids) + "\n")
        for j in range(m):
            pos = 500 if j in (2, 3) else 1000 * (j + 1)
            alt = "G" if (j == 3) else "C"
            f.write("1\t%d\t.\tA\t%s\t.\tPASS\t.\tGT\t" % (pos, alt)
                    + "\t".join("%d|%d" % (h[2 * i, j], h[2 * i + 1, j]) for i in range(n)) + "\n")
    ph = Path(root) / "ph.tsv"
    ph.write_text("FID\tIID\ty\n" + "".join("%s\t%s\t%.6f\n" % (i, i, rng.normal())
                                            for i in ids))
    return vcf, ph, n, m


def test_dot_id_records_at_one_position_get_unique_names(tmp_path):
    vcf, ph, n, m = _dot_id_vcf(tmp_path)
    prep = tmp_path / "prep"
    assert run(["prep", vcf, "auto", ph, prep, "--grm-thin", "1"]) == 0
    mk = json.loads((prep / "markers.json").read_text())[0]
    names = [r[1] for r in mk]
    assert len(mk) == m and len(names) == len(set(names)), names
    at500 = [r for r in mk if r[2] == 500]
    assert len(at500) == 2, at500
    shared = [r[1] for r in at500]
    # the first record keeps the short derived name, the second is qualified
    assert shared[0] == "1:500" and shared[1] != shared[0], shared
    # both records are kept and stay distinguishable
    assert sorted(r[4] for r in at500) == ["C", "G"]


def test_distinct_ids_keep_their_own_names(tmp_path):
    rng = np.random.default_rng(9)
    n, m = 40, 6
    h = rng.binomial(1, 0.4, (2 * n, m))
    ids = ["s%d" % i for i in range(n)]
    vcf = tmp_path / "g.vcf"
    with vcf.open("w") as f:
        f.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
                + "\t".join(ids) + "\n")
        for j in range(m):
            f.write("1\t%d\trs%d\tA\tC\t.\tPASS\t.\tGT\t" % (1000 * (j + 1), j)
                    + "\t".join("%d|%d" % (h[2 * i, j], h[2 * i + 1, j]) for i in range(n)) + "\n")
    ph = tmp_path / "ph.tsv"
    ph.write_text("FID\tIID\ty\n" + "".join("%s\t%s\t%.6f\n" % (i, i, rng.normal()) for i in ids))
    prep = tmp_path / "prep"
    assert run(["prep", vcf, "auto", ph, prep, "--grm-thin", "1"]) == 0
    names = [r[1] for r in json.loads((prep / "markers.json").read_text())[0]]
    assert names == ["rs%d" % j for j in range(m)]
