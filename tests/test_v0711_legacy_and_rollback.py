"""hapdc 0.7.11: two gaps left by 0.7.10.

1. A prep directory written by hapdc <= 0.7.8 records no checksums. `ms` read
   its meta.json, closed it, and then opened the data files; a prep that
   replaced the directory in between made `ms` scan the new phenotypes under
   the trait names of the old meta.json (reproduced on Linux and Windows).
   `ms` now keeps meta.json open while it loads, and for such a directory
   requires every path to still be the file it opened.
2. When a prep commit failed and putting the previous files back also failed,
   0.7.10 deleted the staging directory that held them, and the move-aside
   branch reported the directory as unchanged. The previous files are now kept
   in a `.prep-backup-*` directory named in an accurate error.
"""
import contextlib
import hashlib
import io as _sio
import json
import os

import pytest

import fixture071 as F
from hapdc import cli, io
from test_v079_prep_atomic import run, _digest, _prep, _ms, _p, _shuffled_vcf
from test_v0710_prep_concurrency import _new_pheno, _summary, _race


def _legacy(d):
    """Turn a prep directory into what hapdc <= 0.7.8 wrote (no checksums)."""
    mp = os.path.join(d, "meta.json")
    m = json.load(open(mp))
    for k in ("files", "n_grm", "hapdc_version"):
        m.pop(k, None)
    json.dump(m, open(mp, "w"))
    t = os.path.getmtime(mp)
    for f in ("eig.npz", "K_keep.npy", "hap.npy"):
        os.utime(os.path.join(d, f), (t - 10, t - 10))


# ------------------------------------------------- 1. legacy directory upgraded in place during ms
@pytest.mark.parametrize("stage", ["meta", "opened", "loaded"])
def test_legacy_upgrade_during_ms_never_mislabels(tmp_path, monkeypatch, stage):
    vcf, ph, d = _prep(tmp_path)
    _legacy(d)
    old = _digest(d)
    assert _ms(d, tmp_path / "clean") == 0
    ph2 = _new_pheno(ph, tmp_path / "ph2.txt")
    fired = _race(monkeypatch, stage, lambda: run(["prep", vcf, "auto", ph2, d]))
    rc = _ms(d, tmp_path / "raced")
    assert len(fired) == 1
    if rc == 0:
        # the scan that completed is the scan of the old directory
        assert _summary(tmp_path / "raced")[0] == _summary(tmp_path / "clean")[0]
        assert _p(tmp_path / "raced") == _p(tmp_path / "clean")
    if fired[0] == 0 and stage != "loaded":
        # the new prep landed while ms was still reading: ms must refuse
        assert rc != 0
        assert not os.path.isdir(tmp_path / "raced") or \
            not [x for x in os.listdir(tmp_path / "raced") if x.endswith(".anchors.tsv")]
    if fired[0] != 0:
        # Windows: a file held by ms cannot be renamed; prep stops and the
        # legacy directory is exactly as before
        assert rc == 0
        assert {k: v for k, v in _digest(d).items() if k != cli.PREP_LOCK} == old
        assert not [x for x in os.listdir(d) if x.startswith((".prep-backup-", ".prep-staging-"))]


def test_legacy_directory_without_a_race_still_scans(tmp_path):
    vcf, ph, d = _prep(tmp_path)
    clean = str(tmp_path / "c")
    assert _ms(d, clean) == 0
    _legacy(d)
    rc, err = _run_err(["ms", d, tmp_path / "legacy", 0, "--jobs", "1"] + F.MS_OPTS)
    assert rc == 0
    assert _p(tmp_path / "legacy") == _p(clean)
    assert "records no file checksums" in err


def test_legacy_file_touched_after_it_was_opened_is_refused(tmp_path, monkeypatch):
    # a file whose modification time changes after `ms` opened it (an in-place
    # rewrite) no longer matches what was opened
    vcf, ph, d = _prep(tmp_path)
    _legacy(d)
    tp = os.path.join(d, "traits.npy")

    def touch():
        st = os.stat(tp)
        os.utime(tp, ns=(st.st_atime_ns, st.st_mtime_ns - 5 * 10**9))
        return 0
    _race(monkeypatch, "opened", touch)
    with pytest.raises(io.InputError, match="changed while `ms` was reading"):
        cli._snapshot_prep(d)


# ------------------------------------------------- 2. a failed restore keeps the backup
def _run_err(argv):
    buf = _sio.StringIO()
    with contextlib.redirect_stderr(buf):
        rc = run(argv)
    return rc, buf.getvalue()


def _flaky(monkeypatch, fail_aside=None, fail_place_at=None, fail_restore=None):
    real = os.replace
    n = {"place": 0}

    def flaky(src, dst):
        into_b = ".prep-backup-" in dst
        from_b = ".prep-backup-" in src
        if fail_aside and into_b and os.path.basename(src) == fail_aside:
            raise OSError("simulated failure moving %s aside" % fail_aside)
        if fail_place_at and ".prep-staging-" in src:
            n["place"] += 1
            if n["place"] == fail_place_at:
                raise OSError("simulated failure moving new files in")
        if fail_restore and from_b and os.path.basename(dst) == fail_restore:
            raise OSError("simulated failure restoring %s" % fail_restore)
        return real(src, dst)
    monkeypatch.setattr(os, "replace", flaky)
    return real


@pytest.mark.parametrize("phase", ["aside", "place"])
def test_failed_restore_keeps_the_backup_and_says_so(tmp_path, monkeypatch, phase):
    vcf, ph, d = _prep(tmp_path)
    old = _digest(d)
    vb = _shuffled_vcf(vcf, str(tmp_path / "b.vcf"))
    if phase == "aside":
        # hap.npy cannot be moved aside; restoring the already-moved meta.json fails too
        real = _flaky(monkeypatch, fail_aside="hap.npy", fail_restore="meta.json")
    else:
        # the third new file cannot be moved in; restoring the old hap.npy fails too
        real = _flaky(monkeypatch, fail_place_at=3, fail_restore="hap.npy")
    rc, err = _run_err(["prep", vb, "auto", ph, d])
    assert rc != 0
    monkeypatch.setattr(os, "replace", real)
    assert "unchanged" not in err and "left as it was" not in err
    assert "NOT intact" in err
    bk = [x for x in os.listdir(d) if x.startswith(".prep-backup-")]
    assert len(bk) == 1 and bk[0] in err
    kept = {f: hashlib.md5(open(os.path.join(d, bk[0], f), "rb").read()).hexdigest()
            for f in os.listdir(os.path.join(d, bk[0]))}
    assert "meta.json" in kept
    for f, h in kept.items():
        assert h == old[f]                        # the backup is the previous prep
    assert not os.path.exists(os.path.join(d, "meta.json"))
    assert not [x for x in os.listdir(d) if x.startswith(".prep-staging-")]
    assert not os.path.exists(os.path.join(d, cli.PREP_LOCK))
    with pytest.raises(io.InputError, match="meta.json is missing"):
        cli._check_prep_dir(d)
    # moving the backup back by hand gives the previous prep again
    for f in kept:
        os.replace(os.path.join(d, bk[0], f), os.path.join(d, f))
    assert {k: v for k, v in _digest(d).items() if k in old} == old
    assert _ms(d, tmp_path / "ms") == 0


@pytest.mark.parametrize("phase", ["aside", "place"])
def test_successful_restore_removes_the_backup(tmp_path, monkeypatch, phase):
    vcf, ph, d = _prep(tmp_path)
    old = _digest(d)
    vb = _shuffled_vcf(vcf, str(tmp_path / "b.vcf"))
    real = _flaky(monkeypatch, fail_aside="hap.npy") if phase == "aside" else _flaky(monkeypatch, fail_place_at=3)
    rc, err = _run_err(["prep", vb, "auto", ph, d])
    assert rc != 0
    monkeypatch.setattr(os, "replace", real)
    assert "previous prep unchanged" in err and "NOT intact" not in err
    assert _digest(d) == old
    assert not [x for x in os.listdir(d) if x.startswith((".prep-backup-", ".prep-staging-"))]
