"""Regression tests for the 0.7.13 fixes.

H22: an additive-only kernel request (`--kernel A`, and `--kernel prep`, which
     also maps to A) no longer builds the dominance kernel. It used to abort the
     run for a data set on which the additive kernel is perfectly fine: every
     individual homozygous and allele frequency 1/2 makes the dominance
     deviation -2p^2 = -2q^2 = -1/2 whatever the genotype, so K_D is a constant
     matrix, its centred trace is 0, and `gower` raised "relationship kernel has
     no variation" from a kernel nobody asked for.
H23: `rho` is reported with a 95 % profile-likelihood interval, and "not
     estimated" is decided by whether that interval covers [0, 1] -- not by
     span = 2 (max - min) of the profile nll, which is large for a steep profile
     whose likelihood ratio at the optimum is zero, i.e. exactly the case that
     still printed a bare point estimate in 0.7.12.
H24: `kernels.identifiability` returns a diagnosis for a non-finite kernel
     instead of letting numpy's SVD raise LinAlgError out of matrix_rank.
"""
import argparse
import contextlib
import io as _io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hapdc import cli, core, kernels as KR  # noqa: E402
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


def homozygous_panel(n=40, m=8, seed=3):
    """All individuals homozygous, allele frequency exactly 1/2: the dominance
    deviation is -2p^2 = -2q^2 = -1/2 whatever the genotype, so K_D is constant
    and `gower` finds no variation. Genotypes are 0 or 2 -- no heterozygote."""
    rng = np.random.default_rng(seed)
    hb = np.zeros((n, m), np.int8)
    for j in range(m):
        hb[rng.permutation(n)[:n // 2], j] = 1     # exactly half carry the allele
    H = np.repeat(hb, 2, axis=0)                   # rows 2i, 2i+1 are individual i
    return H, rng.normal(size=n)


def ns(**kw):
    d = dict(kernel_thin="1", kernel_maf="0", kernel="A", loco=False, transform=None)
    d.update(kw)
    return argparse.Namespace(**d)


# ------------------------------------------------------------------ H22: kernel A
def test_the_old_path_still_fails_on_this_panel():
    """The fixture reproduces the reported failure: K_D has no variation."""
    H, y = homozygous_panel()
    m = H.shape[1]
    a, mm, d, dd = KR._contrib(H, np.arange(m), 1, 0.0)
    assert dd > 0                      # the denominator itself is fine
    with pytest.raises(core.AnalysisFailed, match="dominance kernel"):
        KR.from_sums(a, mm, d, dd)


def test_additive_only_kernel_does_not_build_the_dominance_kernel():
    H, y = homozygous_panel()
    n, m = len(y), H.shape[1]
    k = cli._build_kernels(ns(), H, np.arange(2 * n), np.zeros(m, int), np.arange(n), None, y)
    assert k["kind"] == "A" and k["m"] == m
    assert k["D"] is None                   # never built, so never centred
    assert k["rho"] == 0.0 and k["rho_lrt"] == 0.0
    assert np.isfinite(k["S"]).all() and (k["S"] > 0).all()


def test_ad_kernel_refuses_this_panel_naming_the_dominance_kernel():
    H, y = homozygous_panel()
    n, m = len(y), H.shape[1]
    with pytest.raises(core.AnalysisFailed, match="dominance kernel"):
        cli._build_kernels(ns(kernel="AD"), H, np.arange(2 * n), np.zeros(m, int),
                           np.arange(n), None, y)


def test_from_sums_returns_a_missing_dominance_kernel_as_None():
    H, y = homozygous_panel()
    m = H.shape[1]
    a, mm, d, dd = KR._contrib(H, np.arange(m), 1, 0.0)
    KA, KD = KR.from_sums(a, mm, None, 0.0)
    assert KD is None
    # the Gower scaling still centres K_A: trace of the centred kernel is n - 1
    assert np.isfinite(KA).all()
    assert np.trace(KA) == pytest.approx(KA.shape[0] - 1, abs=1e-8)
    # ... and the additive kernel of this panel does have variation
    w = np.linalg.eigvalsh(KA)
    assert w.max() / max(w.min(), 1e-300) > 1e3


def test_combine_tolerates_a_missing_dominance_kernel():
    KA, KD, m = kernel_pair(12)
    for rho in (0.0, 0.25, 1.0):
        assert np.array_equal(KR.combine(KA, None, rho), KA)


# ------------------------------------------- H24: non-finite kernels are diagnosed
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_identifiability_reports_a_non_finite_kernel(bad):
    KA, KD, m = kernel_pair(12)
    KD = KD.copy()
    KD[0, 0] = bad
    r = KR.identifiability(KA, KD)
    assert not r["ok"]
    assert "finite" in r["reason"]
    KA = KA.copy()
    KA[3, 3] = bad
    r = KR.identifiability(KA, KD)
    assert not r["ok"] and "finite" in r["reason"]



# ------------------------------------------- H23: rho carries a profile interval
def dominance_phenotype(KA, KD, rho, rng, noise=0.05):
    """A phenotype drawn from K(rho) = (1 - rho) K_A + rho K_D plus a little
    noise, so the profile likelihood really does peak at `rho`."""
    n = KA.shape[0]
    w, V = np.linalg.eigh(KR.combine(KA, KD, rho) + np.eye(n) * noise)
    return V @ (np.sqrt(np.clip(w, 0.0, None)) * rng.normal(size=n))


def test_fit_rho_returns_a_profile_interval():
    KA, KD, m = kernel_pair(60, n=80, seed=1)
    n = KA.shape[0]
    X = np.ones((n, 1))
    fr = KR.fit_rho(KA, KD, dominance_phenotype(KA, KD, 0.8, np.random.default_rng(5)), X)
    assert fr["flat"] is False, fr
    assert fr["ci_lo"] <= fr["rho_hat"] <= fr["ci_hi"]
    assert 0.0 <= fr["ci_lo"] < fr["ci_hi"] <= 1.0
    assert fr["ci_width"] == pytest.approx(fr["ci_hi"] - fr["ci_lo"])
    assert fr["ci_width"] < 0.5, fr              # informative, and not a boundary artefact
    assert 0.6 < fr["rho_hat"] < 1.0, fr         # recovers the simulated 0.8
    assert fr["rho"] == fr["rho_hat"]            # an estimate, not None
    assert fr["lrt"] > 10, fr                    # a real gain over the additive kernel
    assert fr["n_eval"] >= 11


def test_a_phenotype_without_genetic_signal_gives_an_unestimated_rho():
    """No point estimate is possible when the interval covers [0, 1]. The panel
    passes identifiability() on its geometry alone (60 markers), yet a phenotype
    with no genetic signal leaves the profile flat: 0.7.12 printed
    rho = 1.000 (LRT 0.00) here, which cannot be told from an estimate."""
    KA, KD, m = kernel_pair(60, n=80, seed=1)
    assert KR.identifiability(KA, KD)["ok"]
    n = KA.shape[0]
    X = np.ones((n, 1))
    fr = KR.fit_rho(KA, KD, np.random.default_rng(5).normal(size=n), X)
    assert fr["flat"] is True, fr
    assert fr["rho"] is None and 0.0 <= fr["rho_hat"] <= 1.0
    assert fr["ci_lo"] == pytest.approx(0.0, abs=1e-9)
    assert fr["ci_hi"] == pytest.approx(1.0, abs=1e-9)
    assert fr["lrt"] < 0.5, fr


# ------------------------------------------------------- CLI: what the run prints
def test_ms_labels_an_unestimated_rho_as_na(tmp_path):
    A = F.analysis()
    rc, out, err = run_capture(["ms", A["prep"], tmp_path / "o", 0, "--kernel", "AD",
                                "--kernel-thin", "31", "--jobs", "1"] + F.MS_OPTS)
    assert rc == 0, (out, err)
    assert "null kernel AD: 2 markers" in out, out
    assert "dominance share rho=NA" in out, out      # no point estimate at all
    assert "profile likelihood is flat over [0, 1]" in out, out
    assert "95% profile-likelihood interval" in out, out
    assert "span" not in out, out                    # the misleading quantity is gone
    assert "DominanceShareUnestimated" in out        # machine-readable in the log
    js = json.loads((tmp_path / "o" / "y.summary.json").read_text())
    assert js["null_kernel"]["rho"] is None and js["null_kernel"]["rho_estimated"] is False


def dominance_analysis(tmp_path, n=120, m=40, seed=2, rho=0.9):
    """A prep directory whose trait carries real dominance variance."""
    rng = np.random.default_rng(seed)
    h = rng.binomial(1, 0.4, (2 * n, m)).astype(np.int8)
    ids = ["s%d" % i for i in range(n)]
    vcf = tmp_path / "g.vcf"
    F.write_vcf(vcf, h, ["1"] * m, ids)
    a_, mm, d_, dd = KR._contrib(h, np.arange(m), 1, 0.01)
    KA, KD = KR.from_sums(a_, mm, d_, dd)
    y = dominance_phenotype(KA, KD, rho, rng)
    ph = tmp_path / "ph.tsv"
    ph.write_text("FID\tIID\ty\n" + "".join("%s\t%s\t%.6f\n" % (i, i, v) for i, v in zip(ids, y)))
    prep = tmp_path / "prep"
    assert run(["prep", vcf, "auto", ph, prep, "--grm-thin", "1"]) == 0
    return prep


def test_ms_reports_the_interval_when_rho_is_estimated(tmp_path):
    prep = dominance_analysis(tmp_path)
    rc, out, err = run_capture(["ms", prep, tmp_path / "o", 0, "--kernel", "AD",
                                "--jobs", "1"] + F.MS_OPTS)
    assert rc == 0, (out, err)
    assert "dominance share rho=NA" not in out, out
    assert "DominanceShareUnestimated" not in out, out
    assert "span" not in out, out
    mm = re.search(r"dominance share rho=(\d+\.\d+) .*95% profile-likelihood interval "
                   r"\[(\d+\.\d+), (\d+\.\d+)\]", out)
    assert mm, out
    rho, lo, hi = (float(x) for x in mm.groups())
    assert 0.0 <= lo < rho < hi <= 1.0 and lo < hi
    assert 0.5 < rho < 1.0, out
    js = json.loads(sorted((tmp_path / "o").glob("*.summary.json"))[0].read_text())
    assert js["null_kernel"]["rho_estimated"] is True
    # stdout prints two decimals; the summary keeps the value the interval came from
    assert js["null_kernel"]["rho"] == pytest.approx(rho, abs=0.005)
    assert js["null_kernel"]["rho_ci"] == [pytest.approx(lo, abs=0.005),
                                          pytest.approx(hi, abs=0.005)]


def test_kernel_A_prints_no_dominance_share(tmp_path):
    A = F.analysis()
    rc, out, err = run_capture(["ms", A["prep"], tmp_path / "o", 0, "--kernel", "A",
                                "--jobs", "1"] + F.MS_OPTS)
    assert rc == 0, (out, err)
    assert "null kernel A:" in out
    assert "dominance share" not in out
    assert (tmp_path / "o" / "y.anchors.tsv").exists()


def homozygous_vcf(root, n=60, m=40, seed=7):
    """A prep-ready panel in which every individual is homozygous and every
    marker has allele frequency exactly 1/2 -- K_A has variation, K_D has none."""
    rng = np.random.default_rng(seed)
    hb = np.zeros((n, m), np.int8)
    for j in range(m):
        hb[rng.permutation(n)[: n // 2], j] = 1
    h = np.repeat(hb, 2, axis=0)                  # both haplotypes of i are equal
    ids = ["s%d" % i for i in range(n)]
    F.write_vcf(root / "g.vcf", h, ["1"] * m, ids)
    y = rng.normal(size=n)
    (root / "ph.tsv").write_text("FID\tIID\ty\n"
                                 + "".join("%s\t%s\t%.6f\n" % (i, i, v) for i, v in zip(ids, y)))
    return root / "g.vcf", root / "ph.tsv"


def test_kernel_A_runs_on_a_panel_whose_dominance_kernel_is_constant(tmp_path):
    """H22 end to end: the requested additive kernel is built and the scan runs.
    0.7.12 aborted here, from K_D, which was built and never used."""
    vcf, ph = homozygous_vcf(tmp_path)
    prep = tmp_path / "prep"
    assert run(["prep", str(vcf), "auto", str(ph), str(prep)]) == 0
    rc, out, err = run_capture(["ms", str(prep), tmp_path / "o", 0, "--kernel", "A"] + F.MS_OPTS)
    assert rc == 0, (out, err)
    assert "null kernel A: 40 markers" in out
    assert "dominance" not in out and "dominance" not in err
    assert len(list((tmp_path / "o").glob("*.anchors.tsv"))) == 1


def test_kernel_AD_still_names_the_constant_dominance_kernel(tmp_path):
    """H22: the skip above must not hide the failure when K_D *is* requested."""
    vcf, ph = homozygous_vcf(tmp_path)
    prep = tmp_path / "prep"
    assert run(["prep", str(vcf), "auto", str(ph), str(prep)]) == 0
    rc, out, err = run_capture(["ms", str(prep), tmp_path / "o", 0, "--kernel", "AD"] + F.MS_OPTS)
    assert rc == 2, (out, err)          # AnalysisFailed, not the identifiability InputError
    assert "dominance kernel has no variation" in err
    assert "additive kernel has no variation" not in err
    assert not list((tmp_path / "o").glob("*.anchors.tsv"))
