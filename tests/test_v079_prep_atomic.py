"""hapdc 0.7.9: a failed `prep` never changes an existing prep directory, and
`ms` refuses a prep directory whose files do not come from one prep run.

0.7.8 wrote eig.npz, K_keep.npy and hap.npy before it read the phenotype
files. Rerunning prep into a used directory with a new VCF and a phenotype file
that could not be read stopped with an error, but left the new genotypes and
GRM beside the old phenotypes and meta.json; `ms` then completed on the mixture
with different p-values. prep also returned success with n = 0 when no
phenotype sample matched the VCF.
"""
import hashlib
import json
import os
import shutil

import numpy as np
import pytest

import fixture071 as F
from hapdc import cli, io


def run(argv):
    try:
        return cli.main([str(x) for x in argv])
    finally:
        cli._MS_CTX.clear()


def _digest(d):
    return {f: hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest()
            for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f))}


def _data(tmp_path, seed=11):
    root = tmp_path / ("in%d" % seed)
    root.mkdir()
    vcf, ph, _ = F.make_data(root, n=80, m_per=20, seed=seed)
    return str(vcf), str(ph)


def _shuffled_vcf(vcf, out, seed=3):
    lines = open(vcf).read().splitlines()
    rng = np.random.default_rng(seed)
    head = [l for l in lines if l.startswith("#")]
    body = [l.split("\t") for l in lines if l and not l.startswith("#")]
    perm = rng.permutation(len(body[0]) - 9)
    with open(out, "w") as f:
        f.write("\n".join(head + ["\t".join(r[:9] + [r[9:][j] for j in perm]) for r in body]) + "\n")
    return out


def _prep(tmp_path, name="p"):
    vcf, ph = _data(tmp_path)
    d = tmp_path / name
    assert run(["prep", vcf, "auto", ph, d]) == 0
    return vcf, ph, str(d)


def _ms(d, out, trait=0):
    return run(["ms", d, out, trait, "--jobs", "1"] + F.MS_OPTS)


def _p(out):
    f = [x for x in os.listdir(out) if x.endswith(".anchors.tsv")][0]
    rows = [l.split("\t") for l in open(os.path.join(out, f)) if l.strip() and not l.startswith("#")]
    i = rows[0].index("P")
    return [r[i] for r in rows[1:]]


# ------------------------------------------------- failed reruns leave the directory as it was
def test_rerun_with_missing_phenotype_file_changes_nothing(tmp_path):
    vcf, ph, d = _prep(tmp_path)
    before = _digest(d)
    assert _ms(d, tmp_path / "ms1") == 0
    vb = _shuffled_vcf(vcf, str(tmp_path / "b.vcf"))
    assert run(["prep", vb, "auto", str(tmp_path / "no_such.txt"), d]) != 0
    assert _digest(d) == before
    assert _ms(d, tmp_path / "ms2") == 0
    assert _p(tmp_path / "ms1") == _p(tmp_path / "ms2")


def test_rerun_failing_after_the_vcf_is_read_changes_nothing(tmp_path):
    # the phenotype file exists but repeats a sample: the error is raised after
    # the VCF and GRM are built, which is where 0.7.8 had already written them
    vcf, ph, d = _prep(tmp_path)
    before = _digest(d)
    lines = open(ph).read().splitlines()
    bad = tmp_path / "dup.txt"
    bad.write_text("\n".join(lines + [lines[1]]) + "\n")
    vb = _shuffled_vcf(vcf, str(tmp_path / "b.vcf"))
    assert run(["prep", vb, "auto", bad, d]) != 0
    assert _digest(d) == before
    assert not [x for x in os.listdir(d) if x.startswith(".prep-staging-")]


def test_zero_matched_samples_fail_in_prep_and_write_nothing(tmp_path):
    vcf, ph = _data(tmp_path)
    lines = open(ph).read().splitlines()
    nm = tmp_path / "nomatch.txt"
    rows = [l.split("\t") for l in lines[1:] if l]
    nm.write_text("\n".join([lines[0]] + ["\t".join(["X" + r[0], "X" + r[1]] + r[2:]) for r in rows]) + "\n")
    d = tmp_path / "p0"
    assert run(["prep", vcf, "auto", nm, d]) != 0
    assert not d.exists()


def test_successful_rerun_replaces_every_file(tmp_path):
    vcf, ph, d = _prep(tmp_path)
    m0 = json.load(open(os.path.join(d, "meta.json")))
    vb = _shuffled_vcf(vcf, str(tmp_path / "b.vcf"))
    assert run(["prep", vb, "auto", ph, d]) == 0
    m1 = json.load(open(os.path.join(d, "meta.json")))
    assert m1["files"]["hap.npy"]["md5"] != m0["files"]["hap.npy"]["md5"]
    assert m1["vcf"] == os.path.abspath(vb)
    assert _ms(d, tmp_path / "ms") == 0


# ------------------------------------------------- ms refuses mixed or incomplete directories
def test_ms_refuses_a_file_from_another_prep(tmp_path):
    vcf, ph, d = _prep(tmp_path)
    d2 = str(tmp_path / "q")
    vb = _shuffled_vcf(vcf, str(tmp_path / "b.vcf"))
    assert run(["prep", vb, "auto", ph, d2]) == 0
    shutil.copy(os.path.join(d2, "hap.npy"), os.path.join(d, "hap.npy"))
    with pytest.raises(io.InputError, match="inconsistent"):
        cli._check_prep_dir(d)
    assert _ms(d, tmp_path / "ms") != 0
    assert not os.path.exists(tmp_path / "ms" / "y.anchors.tsv")


def test_ms_refuses_a_directory_without_meta(tmp_path):
    vcf, ph, d = _prep(tmp_path)
    os.remove(os.path.join(d, "meta.json"))
    with pytest.raises(io.InputError, match="meta.json is missing"):
        cli._check_prep_dir(d)


@pytest.mark.parametrize("phase", ["aside", "place", "place_norestore"])
def test_interrupted_commit_leaves_a_directory_ms_refuses(tmp_path, monkeypatch, phase):
    # 0.7.10: a crash while the old files are moved aside, or while the new
    # ones are moved in, restores the previous prep; only if that restore also
    # fails is the directory left without meta.json, which `ms` refuses.
    vcf, ph, d = _prep(tmp_path)
    old = _digest(d)
    vb = _shuffled_vcf(vcf, str(tmp_path / "b.vcf"))
    real, n = os.replace, {"place": 0}

    def flaky(src, dst):
        into_old = ".prep-backup-" in dst
        from_old = ".prep-backup-" in src
        staged = ".prep-staging-" in src and not from_old and not into_old
        if phase == "aside" and into_old and os.path.basename(src) == "hap.npy":
            raise OSError("simulated crash moving old files aside")
        if phase.startswith("place") and staged:
            n["place"] += 1
            if n["place"] == 3:
                raise OSError("simulated crash moving new files in")
        if phase == "place_norestore" and from_old and os.path.basename(dst) == "hap.npy":
            raise OSError("simulated crash restoring")
        return real(src, dst)
    monkeypatch.setattr(os, "replace", flaky)
    assert cli.main(["prep", vb, "auto", ph, d]) != 0
    monkeypatch.setattr(os, "replace", real)
    assert not [x for x in os.listdir(d) if x.startswith(".prep-staging-")]
    assert not os.path.exists(os.path.join(d, cli.PREP_LOCK))
    if phase == "place_norestore":
        # 0.7.11: the previous files are kept in the backup, not deleted
        bk = [x for x in os.listdir(d) if x.startswith(".prep-backup-")]
        assert len(bk) == 1
        assert hashlib.md5(open(os.path.join(d, bk[0], "hap.npy"), "rb").read()).hexdigest() == old["hap.npy"]
        assert not os.path.exists(os.path.join(d, "meta.json"))
        with pytest.raises(io.InputError, match="meta.json is missing"):
            cli._check_prep_dir(d)
    else:
        assert _digest(d) == old
        assert _ms(d, tmp_path / "ms") == 0


def test_legacy_mixed_directory_is_refused_and_clean_one_runs(tmp_path):
    vcf, ph, d = _prep(tmp_path)
    mp = os.path.join(d, "meta.json")
    m = json.load(open(mp))
    m.pop("files"); m.pop("n_grm"); m.pop("hapdc_version")
    json.dump(m, open(mp, "w"))
    t = os.path.getmtime(mp)
    for f in ("eig.npz", "K_keep.npy", "hap.npy"):
        os.utime(os.path.join(d, f), (t - 10, t - 10))
    cli._check_prep_dir(d)                       # clean legacy: warning only
    assert _ms(d, tmp_path / "ms_ok") == 0
    os.utime(os.path.join(d, "hap.npy"), (t + 60, t + 60))
    with pytest.raises(io.InputError, match="newer than meta.json"):
        cli._check_prep_dir(d)


def test_shape_check_catches_mismatched_sample_counts(tmp_path):
    vcf, ph, d = _prep(tmp_path)
    meta_j = json.load(open(os.path.join(d, "meta.json")))
    H = np.load(os.path.join(d, "hap.npy"))
    Y = np.load(os.path.join(d, "traits.npy"))
    K = np.load(os.path.join(d, "K_keep.npy"))
    keep = np.load(os.path.join(d, "keep.npy"))
    mk = json.load(open(os.path.join(d, "markers.json")))[0]
    cli._check_prep_shapes(d, meta_j, H, Y, K, keep, mk)
    with pytest.raises(io.InputError, match="haplotype rows"):
        cli._check_prep_shapes(d, meta_j, H[:-2], Y, K, keep, mk)
    with pytest.raises(io.InputError, match="traits.npy"):
        cli._check_prep_shapes(d, meta_j, H, Y[:-1], K, keep, mk)
