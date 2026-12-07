"""hapdc 0.7.10: `ms` reads one consistent snapshot of a prep directory, and
two preps cannot interleave their files in one directory.

0.7.9 checked the prep files by path and then loaded them by path again. A
prep that rewrote the directory between the two steps made `ms` return
success with the old trait name on the new phenotypes, and the fingerprint
and provenance (hashed by path at the end of the run) could describe files
the scan never used.
"""
import json
import os

import numpy as np
import pytest

import fixture071 as F
from hapdc import cli, io
from test_v079_prep_atomic import run, _digest, _data, _prep, _ms, _p


def _new_pheno(ph, out, seed=5):
    """Same samples, permuted trait values, renamed trait columns."""
    lines = open(ph).read().splitlines()
    head = lines[0].split("\t")
    rows = [l.split("\t") for l in lines[1:] if l]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(rows))
    new = [r[:2] + rows[perm[i]][2:] for i, r in enumerate(rows)]
    with open(out, "w") as f:
        f.write("\n".join(["\t".join(head[:2] + [h + "_new" for h in head[2:]])]
                          + ["\t".join(r) for r in new]) + "\n")
    return str(out)


def _summary(out):
    f = [x for x in os.listdir(out) if x.endswith(".summary.json")][0]
    return f, json.load(open(os.path.join(out, f)))


def _prov_md5(summ, fn):
    ins = summ["provenance"]["inputs"]
    return [v["md5"] for v in ins.values() if os.path.basename(v["path"]) == fn][0]


def _race(monkeypatch, stage, action):
    fired = []
    real = cli._race_point

    def hook(st, data):
        real(st, data)
        if st == stage and not fired:
            fired.append(action())
    monkeypatch.setattr(cli, "_race_point", hook)
    return fired


# ------------------------------------------------- prep rewrites the directory while ms reads it
def test_rewrite_after_meta_is_read_is_refused(tmp_path, monkeypatch):
    vcf, ph, d = _prep(tmp_path)
    ph2 = _new_pheno(ph, tmp_path / "ph2.txt")
    old = _digest(d)
    assert _ms(d, tmp_path / "clean") == 0
    fired = _race(monkeypatch, "meta", lambda: run(["prep", vcf, "auto", ph2, d]))
    rc = _ms(d, tmp_path / "ms")
    assert len(fired) == 1
    if fired[0] == 0:
        # POSIX: the new prep landed after meta.json was read; ms refuses
        assert rc != 0
        assert not [x for x in os.listdir(tmp_path / "ms") if x.endswith(".anchors.tsv")] \
            if os.path.isdir(tmp_path / "ms") else True
    else:
        # Windows (0.7.11): ms holds meta.json open, so prep cannot move it
        # aside; prep stops, the directory is unchanged and ms scans it
        assert rc == 0 and _p(tmp_path / "ms") == _p(tmp_path / "clean")
        assert {k: v for k, v in _digest(d).items() if k != cli.PREP_LOCK} == old


@pytest.mark.parametrize("stage", ["opened", "loaded"])
def test_rewrite_after_files_are_open_does_not_reach_the_scan(tmp_path, monkeypatch, stage):
    vcf, ph, d = _prep(tmp_path)
    old = _digest(d)
    assert _ms(d, tmp_path / "clean") == 0
    ph2 = _new_pheno(ph, tmp_path / "ph2.txt")
    fired = _race(monkeypatch, stage, lambda: run(["prep", vcf, "auto", ph2, d]))
    assert _ms(d, tmp_path / "raced") == 0
    assert len(fired) == 1
    # the raced scan is the scan of the old directory: same trait, same P values
    assert _summary(tmp_path / "raced")[0] == _summary(tmp_path / "clean")[0]
    assert _p(tmp_path / "raced") == _p(tmp_path / "clean")
    s = _summary(tmp_path / "raced")[1]
    for fn in ("meta.json", "traits.npy", "hap.npy"):
        assert _prov_md5(s, fn) == old[fn]
    assert s["fingerprint"]["prep_md5"] == _summary(tmp_path / "clean")[1]["fingerprint"]["prep_md5"]
    if fired[0] == 0:
        # POSIX: the rename succeeds; the directory now holds the new prep
        assert _digest(d)["traits.npy"] != old["traits.npy"]
        monkeypatch.setattr(cli, "_race_point", lambda st, data: None)
        assert _ms(d, tmp_path / "after") == 0
        assert _summary(tmp_path / "after")[0] != _summary(tmp_path / "clean")[0]
    else:
        # Windows: a mapped hap.npy cannot be renamed; prep stops and puts
        # every file back, so the directory is exactly as before
        assert {k: v for k, v in _digest(d).items() if k != cli.PREP_LOCK} == old
    assert not os.path.exists(os.path.join(d, cli.PREP_LOCK))
    assert not [x for x in os.listdir(d) if x.startswith(".prep-staging-")]


# ------------------------------------------------- two preps into one directory
def test_prep_refuses_a_directory_locked_by_another_prep(tmp_path):
    vcf, ph, d = _prep(tmp_path)
    old = _digest(d)
    lock = os.path.join(d, cli.PREP_LOCK)
    open(lock, "w").write("pid=1 host=x started=now\n")
    ph2 = _new_pheno(ph, tmp_path / "ph2.txt")
    assert run(["prep", vcf, "auto", ph2, d]) != 0
    assert {k: v for k, v in _digest(d).items() if k != cli.PREP_LOCK} == old
    assert os.path.exists(lock)          # someone else's lock is not removed
    os.remove(lock)
    assert run(["prep", vcf, "auto", ph2, d]) == 0
    assert not os.path.exists(lock)


def test_prep_running_inside_a_commit_is_refused(tmp_path, monkeypatch):
    # the second prep arrives while the first is replacing files
    vcf, ph, d = _prep(tmp_path)
    ph2 = _new_pheno(ph, tmp_path / "ph2.txt")
    ph3 = _new_pheno(ph, tmp_path / "ph3.txt", seed=9)
    real = cli._prep_commit_locked
    inner = []

    def slow(out, writers, meta_d):
        if not inner:
            inner.append(run(["prep", vcf, "auto", ph3, d]))
        return real(out, writers, meta_d)
    monkeypatch.setattr(cli, "_prep_commit_locked", slow)
    assert run(["prep", vcf, "auto", ph2, d]) == 0
    assert inner and inner[0] != 0
    m = json.load(open(os.path.join(d, "meta.json")))
    assert m["traits"][0].endswith("_new")
    # the committed directory is the second prep's, not the refused one and not a mixture
    import hashlib
    d2 = str(tmp_path / "ref")
    assert run(["prep", vcf, "auto", ph2, d2]) == 0
    m2 = json.load(open(os.path.join(d2, "meta.json")))
    md = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
    for fn in ("traits.npy", "hap.npy", "K_keep.npy"):
        assert m["files"][fn]["md5"] == m2["files"][fn]["md5"] == md(os.path.join(d, fn))
    monkeypatch.setattr(cli, "_prep_commit_locked", real)
    assert _ms(d, tmp_path / "ms") == 0


def test_ms_names_the_lock_when_meta_is_missing(tmp_path):
    vcf, ph, d = _prep(tmp_path)
    os.remove(os.path.join(d, "meta.json"))
    open(os.path.join(d, cli.PREP_LOCK), "w").write("pid=7 host=h started=t\n")
    with pytest.raises(io.InputError, match="being|writing this directory"):
        cli._check_prep_dir(d)


def test_snapshot_arrays_equal_plain_loads(tmp_path):
    vcf, ph, d = _prep(tmp_path)
    meta, arr, pins = cli._snapshot_prep(d)
    assert np.array_equal(np.asarray(arr["Hall"]), np.load(os.path.join(d, "hap.npy")))
    assert np.array_equal(arr["Y"], np.load(os.path.join(d, "traits.npy")), equal_nan=True)
    assert np.array_equal(arr["keep_rows"], np.load(os.path.join(d, "keep.npy")))
    assert pins[os.path.join(d, "hap.npy")]["md5"] == meta["files"]["hap.npy"]["md5"]
