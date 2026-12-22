
"""hapdc.cli -- command line entry points: prep, ms, merge, report, selftest."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from . import core, io, report, scan


def _mkout(p):
    os.makedirs(p, exist_ok=True)
    return p


def _sha256(path, bs=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


_MD5_CACHE = {}


# Hashes of the prep files exactly as `ms` read them (0.7.10). While `ms` runs,
# the fingerprint and summary.json provenance use these instead of re-reading
# the files by path, so a prep that rewrites the directory during the scan
# cannot make the record describe files the scan never used.
_PINNED = {}


def _pin_key(path):
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def _md5(path, bs=1 << 22):
    import hashlib
    pk = _pin_key(path)
    if pk in _PINNED:
        return _PINNED[pk]["md5"]
    st = os.stat(path)
    ck = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    if ck in _MD5_CACHE:
        return _MD5_CACHE[ck]
    _MD5_CACHE[ck] = _md5_raw(path, bs)
    return _MD5_CACHE[ck]


def _md5_raw(path, bs=1 << 22):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def _input_key(path, md5):
    """Unique provenance key of one input file: normalised absolute path + MD5."""
    return "%s#md5=%s" % (os.path.normcase(os.path.realpath(os.path.abspath(path))), md5)


def _input_record(path, role=None):
    md5 = _md5(path)
    pin = _PINNED.get(_pin_key(path))
    rec = dict(path=os.path.realpath(os.path.abspath(path)),
               bytes=(pin["bytes"] if pin else os.path.getsize(path)),
               md5=md5, sha256=(pin["sha256"] if pin else _sha256(path)))
    if role:
        rec["role"] = role
    return _input_key(path, md5), rec


def _provenance(a, files, roles=None):
    """Software version, command line, environment and input hashes for summary.json.

    `inputs` is keyed by the normalised absolute path plus the MD5 of the file,
    so two inputs with the same file name in different directories (for
    example per-chromosome tables of one trait) are both recorded. A file passed
    twice is recorded once, with every role it was passed under."""
    import platform
    import scipy
    from . import __version__
    roles = list(roles) if roles is not None else [None] * len(files)
    inputs = {}
    for f, ro in zip(files, roles):
        if not f or (not os.path.exists(f) and _pin_key(f) not in _PINNED):
            continue
        k, rec = _input_record(f, ro)
        if k in inputs:
            prev = inputs[k].get("role")
            if ro and prev and ro not in prev.split(","):
                inputs[k]["role"] = prev + "," + ro
            continue
        inputs[k] = rec
    return dict(hapdc_version=__version__, argv=sys.argv, command=a.cmd,
                options={k: v for k, v in vars(a).items() if k != "func"},
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                inputs=inputs, n_inputs=len(inputs))


# ---------------------------------------------------------------- prep directory integrity (0.7.9)
# A prep directory is one consistent set of files. 0.7.8 and earlier wrote the
# genotype, GRM and eigen files before the phenotypes were read, so a rerun
# into the same directory that failed on its phenotype file left new genotypes
# next to old phenotypes and an old meta.json, and `ms` then ran on the mixture.
# prep now (1) checks every input before reading, (2) builds everything in
# memory, (3) writes into a staging directory, (4) removes the old meta.json,
# moves the data files in and writes meta.json last. meta.json records the MD5
# of every data file; `ms` refuses a directory whose files do not match it.
PREP_DATA = (("eig", "eig.npz"), ("K", "K_keep.npy"), ("hap", "hap.npy"), ("traits", "traits.npy"),
             ("keep", "keep.npy"), ("markers", "markers.json"))


def _prep_check_inputs(a):
    miss = []
    if not os.path.isfile(a.vcf):
        miss.append("VCF %s" % a.vcf)
    if a.grm != "auto":
        miss += ["GRM file %s" % (a.grm + x) for x in (".grm.id", ".grm.bin") if not os.path.isfile(a.grm + x)]
    miss += ["phenotype file %s" % p for p in a.pheno.split(",") if not os.path.isfile(p)]
    if miss:
        raise io.InputError("prep: input not found: %s; nothing was written to %s" % ("; ".join(miss), a.out))
    if os.path.exists(a.out) and not os.path.isdir(a.out):
        raise io.InputError("prep: output %s exists and is not a directory" % a.out)


def _prep_commit(out, writers, meta_d):
    """Write every prep file into a staging directory inside `out`, then
    replace the directory contents: old meta.json first (so an interrupted
    commit leaves a directory `ms` refuses), data files next, meta.json last."""
    import tempfile
    import shutil
    os.makedirs(out, exist_ok=True)
    lock = _prep_lock(out)
    try:
        _prep_commit_locked(out, writers, meta_d)
    finally:
        _prep_unlock(lock)


PREP_LOCK = ".prep.lock"


def _prep_lock(out):
    """Exclusive lock on a prep directory while prep replaces its files (0.7.10).
    A second prep into the same directory stops instead of interleaving its
    files with the first; `ms` reports the lock when it finds meta.json absent."""
    import socket
    import time
    p = os.path.join(out, PREP_LOCK)
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            who = open(p).read().strip()
        except OSError:
            who = "?"
        raise io.InputError("prep: %s is being written by another prep (lock %s: %s); nothing was written. "
                            "Wait for it to finish, or write to a new directory. If no prep is running (a "
                            "killed run), delete the lock file" % (out, p, who))
    with os.fdopen(fd, "w") as f:
        f.write("pid=%d host=%s started=%s\n" % (os.getpid(), socket.gethostname(),
                                                   time.strftime("%Y-%m-%dT%H:%M:%S")))
    return p


def _prep_unlock(p):
    try:
        os.remove(p)
    except OSError:
        pass


def _prep_restore(out, bak, moved, placed):
    """Put the files moved aside into `bak` back into `out` (0.7.11).

    New files already placed are removed or overwritten; data files go back
    first and meta.json last, and only if every data file is back, so a
    directory that cannot be fully restored has no meta.json and `ms` refuses
    it. Returns (lost, meta_left): files still only in `bak`, and whether a
    meta.json could not be removed from `out` after an incomplete restore."""
    lost = []
    for fn in placed:
        if fn not in moved:
            try:
                os.remove(os.path.join(out, fn))
            except FileNotFoundError:
                pass
            except OSError:
                lost.append(fn)
    for fn in [f for f in moved if f != "meta.json"]:
        try:
            os.replace(os.path.join(bak, fn), os.path.join(out, fn))
        except OSError:
            lost.append(fn)
    if "meta.json" in moved:
        if lost:
            lost.append("meta.json")      # kept in the backup on purpose
        else:
            try:
                os.replace(os.path.join(bak, "meta.json"), os.path.join(out, "meta.json"))
            except OSError:
                lost.append("meta.json")
    meta_left = False
    if lost and os.path.exists(os.path.join(out, "meta.json")):
        try:
            os.remove(os.path.join(out, "meta.json"))
        except OSError:
            meta_left = True
    return lost, meta_left


def _prep_restore_error(out, bak, e, lost, meta_left, phase):
    if not lost:
        return io.InputError("prep: %s the files in %s failed (%s%s). Every previous file was put back, so the "
                             "directory holds the previous prep unchanged; nothing new was written. Write to a new "
                             "directory, or rerun when that scan has finished"
                             % (phase, out, e, "; is `hapdc ms` reading this directory?" if phase == "moving aside" else ""))
    return io.InputError(
        "prep: %s the files in %s failed (%s), and putting the previous files back also failed for %s. The previous "
        "prep is NOT intact in %s; its files are kept in %s (copy them back by hand once the cause is fixed, or delete "
        "the directory and rerun prep). %s" % (
            phase, out, e, ", ".join(lost), out, bak,
            "WARNING: meta.json could not be removed from %s; do not run `hapdc ms` on it." % out if meta_left else
            "%s has no meta.json, so `hapdc ms` refuses it." % out))


def _prep_commit_locked(out, writers, meta_d):
    import tempfile
    import shutil
    stage = tempfile.mkdtemp(prefix=".prep-staging-", dir=out)
    bak = None
    keep_bak = False
    try:
        files = {}
        for key, fn in PREP_DATA:
            p = os.path.join(stage, fn)
            writers[key](p)
            if not os.path.isfile(p):
                raise RuntimeError("prep: staging file %s was not written" % p)
            files[fn] = dict(md5=_md5_raw(p), bytes=os.path.getsize(p))
        meta_d = dict(meta_d, files=files)
        with open(os.path.join(stage, "meta.json"), "w") as f:
            json.dump(meta_d, f, indent=1)
        # Move the old files aside first (meta.json first) into a backup
        # directory, then move the new ones in (meta.json last). If either step
        # fails the old files are put back; if that also fails the backup is
        # kept and named in the error, never deleted.
        bak = tempfile.mkdtemp(prefix=".prep-backup-", dir=out)
        moved, placed = [], []
        try:
            for fn in ["meta.json"] + [fn for _, fn in PREP_DATA]:
                src = os.path.join(out, fn)
                if os.path.exists(src):
                    os.replace(src, os.path.join(bak, fn))
                    moved.append(fn)
        except OSError as e:
            lost, meta_left = _prep_restore(out, bak, moved, placed)
            keep_bak = bool(lost)
            raise _prep_restore_error(out, bak, e, lost, meta_left, "moving aside")
        try:
            for fn in [fn for _, fn in PREP_DATA] + ["meta.json"]:
                os.replace(os.path.join(stage, fn), os.path.join(out, fn))
                placed.append(fn)
        except OSError as e:
            lost, meta_left = _prep_restore(out, bak, moved, placed)
            keep_bak = bool(lost)
            raise _prep_restore_error(out, bak, e, lost, meta_left, "replacing")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if bak is not None and not keep_bak:
            shutil.rmtree(bak, ignore_errors=True)


def _race_point(stage, data):
    """No-op. Tests replace it to run a second command at a fixed point while
    `ms` reads a prep directory ("meta": meta.json read, data files not yet
    opened; "opened": every data file open and hashed; "loaded": arrays in
    memory, handles closed)."""


def _prep_lock_note(data):
    p = os.path.join(data, PREP_LOCK)
    if os.path.exists(p):
        try:
            who = open(p).read().strip()
        except OSError:
            who = "?"
        return " A prep is writing this directory right now (lock %s: %s)." % (p, who)
    return ""


def _file_ident(st):
    """Identity of a file for the legacy snapshot check: device, inode (file
    index on Windows), size and modification time in ns."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _snapshot_prep(data, load=True):
    """Read one consistent prep directory (0.7.10).

    meta.json is read once; every data file is opened once, hashed from that
    open handle and, with load=True, loaded from the same handle (hap.npy is
    memory-mapped from it). The arrays used by the scan are therefore exactly
    the bytes whose checksums were compared with meta.json, even if another
    prep replaces the directory contents while `ms` is reading or running: a
    replacement before a file is opened makes its checksum disagree and `ms`
    stops; one after it is opened does not reach this run.
    Returns (meta, arrays, pins); pins maps each file to md5/sha256/bytes."""
    import hashlib
    mp = os.path.join(data, "meta.json")
    try:
        mf = open(mp, "rb")
    except FileNotFoundError:
        raise io.InputError("%s is not a complete prep directory: meta.json is missing (an interrupted or "
                            "failed `hapdc prep`?).%s Rerun prep, preferably into a new directory"
                            % (data, _prep_lock_note(data)))
    # meta.json stays open until every data file is loaded: a prep cannot then
    # rename it on Windows, and on POSIX the held handle lets the legacy path
    # below detect that the directory was replaced after meta.json was read
    try:
        mb = mf.read()
    except BaseException:
        mf.close()
        raise
    meta_j = json.loads(mb.decode("utf8"))
    pins = {mp: dict(md5=hashlib.md5(mb).hexdigest(), sha256=hashlib.sha256(mb).hexdigest(), bytes=len(mb))}
    _race_point("meta", data)
    rec = meta_j.get("files")
    handles, bad = {}, []
    ident = {mp: _file_ident(os.fstat(mf.fileno()))}
    try:
        for _, fn in PREP_DATA:
            p = os.path.join(data, fn)
            try:
                f = open(p, "rb")
            except FileNotFoundError:
                bad.append("%s missing" % fn)
                continue
            handles[fn] = f
            ident[p] = _file_ident(os.fstat(f.fileno()))
            h5, h2, nb = hashlib.md5(), hashlib.sha256(), 0
            for b in iter(lambda: f.read(1 << 22), b""):
                h5.update(b); h2.update(b); nb += len(b)
            f.seek(0)
            pins[p] = dict(md5=h5.hexdigest(), sha256=h2.hexdigest(), bytes=nb, mtime=os.fstat(f.fileno()).st_mtime)
            if rec and fn in rec and (nb != rec[fn]["bytes"] or pins[p]["md5"] != rec[fn]["md5"]):
                bad.append("%s differs from the file this prep wrote" % fn)
        _race_point("opened", data)
        if rec:
            if bad:
                raise io.InputError("prep directory %s is inconsistent: %s. Its files do not come from one prep "
                                    "run (a later prep into the same directory failed part-way, or is rewriting "
                                    "it now).%s Rerun prep into a new directory"
                                    % (data, "; ".join(bad), _prep_lock_note(data)))
        else:
            # hapdc <= 0.7.8 wrote eig.npz, K_keep.npy and hap.npy first and
            # meta.json last, so in a directory from one run none of the three is
            # newer than meta.json. A later prep that failed after its genotype
            # step leaves them newer: that is the mixed state, refused here.
            mt = os.fstat(mf.fileno()).st_mtime
            newer = [fn for fn in ("eig.npz", "K_keep.npy", "hap.npy")
                     if os.path.join(data, fn) in pins and pins[os.path.join(data, fn)]["mtime"] > mt + 2]
            if newer:
                raise io.InputError("prep directory %s (hapdc <= 0.7.8) is inconsistent: %s newer than meta.json, "
                                    "so a later prep into this directory failed after replacing the genotype files "
                                    "and the phenotypes and metadata are from an earlier run. Rerun prep into a new "
                                    "directory" % (data, ", ".join(newer)))
            print("warning: prep directory %s was written by hapdc <= 0.7.8 and records no file checksums; only "
                  "file times and shapes can be checked. If prep was ever rerun into this directory, rebuild it"
                  % data, file=sys.stderr, flush=True)
        arrays = None
        if load:
            need = ("hap.npy", "traits.npy", "K_keep.npy", "keep.npy", "markers.json")
            miss = [fn for fn in need if fn not in handles]
            if miss:
                raise io.InputError("prep directory %s is incomplete: %s missing.%s Rerun prep into a new directory"
                                    % (data, ", ".join(miss), _prep_lock_note(data)))
            arrays = dict(Hall=_memmap_npy(handles["hap.npy"]),
                          Y=np.load(handles["traits.npy"]),
                          K=np.load(handles["K_keep.npy"]).astype(float),
                          keep_rows=np.load(handles["keep.npy"]),
                          markers=[tuple(x) for x in json.loads(handles["markers.json"].read().decode("utf8"))[0]])
        if not rec:
            # 0.7.11: a legacy meta.json records no checksums, so nothing above
            # ties the data files to the meta.json that was read. Require that,
            # now that every file is loaded, each path in the directory is still
            # the very file this run opened and that none of them was rewritten:
            # then meta.json and the data were one directory at this moment.
            # A prep that replaced the directory after meta.json was read
            # (moving files aside, placing new ones, meta.json last) always
            # fails this test, so its phenotypes cannot be scanned under the
            # trait names of the earlier meta.json.
            f_all = dict(handles)
            f_all["meta.json"] = mf
            moved = []
            for fn, f in sorted(f_all.items()):
                p = os.path.join(data, fn)
                try:
                    now = _file_ident(os.stat(p))
                except OSError:
                    now = None
                if now != ident[p] or _file_ident(os.fstat(f.fileno())) != ident[p]:
                    moved.append(fn)
            if moved:
                raise io.InputError("prep directory %s (hapdc <= 0.7.8, no checksums) changed while `ms` was reading "
                                    "it: %s no longer the file%s read at the start, so the trait names in "
                                    "meta.json and the data cannot be shown to come from one prep run.%s Rerun "
                                    "`ms` when no prep is writing this directory (a prep by hapdc >= 0.7.9 also "
                                    "adds the checksums that make this check unnecessary)"
                                    % (data, ", ".join(moved), " is" if len(moved) == 1 else "s are",
                                       _prep_lock_note(data)))
        for v in pins.values():
            v.pop("mtime", None)
        return meta_j, arrays, pins
    finally:
        for f in handles.values():
            f.close()
        mf.close()


def _memmap_npy(f):
    """Memory-map an .npy file from an open handle (the mapping keeps the bytes
    of that handle, not whatever later sits at the same path)."""
    f.seek(0)
    ver = np.lib.format.read_magic(f)
    rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = rd(f)
    off = f.tell()
    if dtype.hasobject:
        raise io.InputError("hap.npy holds Python objects; not a hapdc prep file")
    if int(np.prod(shape)) == 0:
        return np.empty(shape, dtype=dtype, order="F" if fortran else "C")
    return np.memmap(f, dtype=dtype, mode="r", offset=off, shape=shape, order="F" if fortran else "C")


def _check_trait_index(trait, Y, meta_j):
    """Refuse a trait index outside the prepared columns (0.7.12, H20).

    The index used to go straight into Y[:, trait]: too large raised a bare
    numpy IndexError with a traceback, and a negative index wrapped around to
    the last trait and silently ran a full scan on a phenotype nobody asked for.
    """
    names = list(meta_j.get("traits") or [])
    ncol = int(Y.shape[1]) if Y.ndim == 2 else 0
    if isinstance(trait, bool) or not isinstance(trait, (int, np.integer)):
        raise SystemExit("trait index %r is not an integer (prepared traits: %s)"
                         % (trait, ", ".join("%d=%s" % (i, t) for i, t in enumerate(names)) or "none"))
    if trait < 0 or trait >= ncol:
        raise SystemExit("trait index %d is out of range: the prep directory has %d trait column%s%s"
                         % (trait, ncol, "" if ncol == 1 else "s",
                            (" (%s)" % ", ".join("%d=%s" % (i, t) for i, t in enumerate(names)))
                            if names else ""))


def _check_prep_dir(data):
    """Refuse a prep directory that is incomplete or whose files do not belong
    together. Returns the parsed meta.json (checks only; `ms` uses _snapshot_prep)."""
    return _snapshot_prep(data, load=False)[0]


def _check_prep_shapes(data, meta_j, Hall, Y, K, keep_rows, markers):
    n, ng = len(meta_j["ids"]), K.shape[0]
    probs = []
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        probs.append("K_keep.npy is not square %s" % (K.shape,))
    if Hall.shape[0] != 2 * ng:
        probs.append("hap.npy has %d haplotype rows, K_keep.npy %d samples" % (Hall.shape[0], ng))
    if "n_grm" in meta_j and meta_j["n_grm"] != ng:
        probs.append("meta.json n_grm %d, K_keep.npy %d samples" % (meta_j["n_grm"], ng))
    if Y.shape[0] != n or len(keep_rows) != n or meta_j.get("n", n) != n:
        probs.append("traits.npy %d rows, keep.npy %d, meta.json %d samples" % (Y.shape[0], len(keep_rows), n))
    if len(keep_rows) and (keep_rows.min() < 0 or keep_rows.max() >= ng):
        probs.append("keep.npy indexes outside the %d GRM samples" % ng)
    if len(markers) != Hall.shape[1] or meta_j.get("m", len(markers)) != len(markers):
        probs.append("markers.json %d markers, hap.npy %d, meta.json %s"
                     % (len(markers), Hall.shape[1], meta_j.get("m")))
    if Y.ndim != 2 or Y.shape[1] != len(meta_j.get("traits", [])):
        probs.append("traits.npy has %s columns, meta.json lists %d traits"
                     % (Y.shape[1] if Y.ndim == 2 else "?", len(meta_j.get("traits", []))))
    if n == 0:
        probs.append("no sample with a phenotype")
    if probs:
        raise io.InputError("prep directory %s is inconsistent: %s. Rerun prep into a new directory"
                            % (data, "; ".join(probs)))


# ---------------------------------------------------------------- prep
def cmd_prep(a):
    if a.grm_thin < 1:
        raise SystemExit("--grm-thin must be >= 1 (got %d)" % a.grm_thin)
    if a.nmax is not None and a.nmax < 1:
        raise SystemExit("--nmax must be >= 1 (got %d)" % a.nmax)
    # 0.7.9: every input is checked before anything is read or written, so a
    # failed prep never touches an existing output directory.
    _prep_check_inputs(a)
    ids, H, meta, dropped = io.read_vcf(a.vcf, a.nmax,
                                        unphased="skip" if getattr(a, "skip_unphased", False) else "error")
    if a.grm == "auto":
        # VanRaden GRM from every --grm-thin-th marker (MAF > 0.01)
        G = (H[0::2, ::a.grm_thin] + H[1::2, ::a.grm_thin]).astype(np.float32)
        pf = G.mean(0) / 2; ok_ = (pf > 0.01) & (pf < 0.99)
        if not ok_.any():
            raise io.InputError("grm=auto: no marker with 0.01 < allele frequency < 0.99 among every "
                                "--grm-thin %d-th marker" % a.grm_thin)
        Z = (G[:, ok_] - 2 * pf[ok_]) / np.sqrt(2 * pf[ok_] * (1 - pf[ok_]))
        gids, K = list(ids), (Z @ Z.T / Z.shape[1]).astype(float)
        print("GRM computed from %d markers" % Z.shape[1], flush=True)
    else:
        gids, K, gfids = io.read_grm(a.grm, return_fid=True)
    vids = list(ids)
    # one-to-one sample mapping; repeated identifiers stop here (io.match_ids)
    if a.grm == "auto":
        keep_ids, order, gorder = list(vids), list(range(len(vids))), list(range(len(vids)))
        id_mode = "iid"
    else:
        keep_ids, order, gorder, id_mode = io.match_ids(vids, gids, gfids, return_mode=True)
    if not keep_ids:
        raise SystemExit("no sample of the VCF is in the GRM")
    m = H.shape[1]
    # H is (n_hap, m); rows 2j, 2j+1 are the two haplotypes of sample j
    H = np.ascontiguousarray(H.reshape(len(vids), 2, m)[order, :, :].reshape(2 * len(order), m))
    K = K[np.ix_(gorder, gorder)]
    n = len(keep_ids)
    S, U = np.linalg.eigh(K)
    # A relationship matrix with clearly negative eigenvalues is not a
    # covariance matrix; clipping them would silently analyse a different
    # matrix (C03). Rounding-level negatives (float32 GCTA files) are tolerated.
    neg_tol = 1e-4 * max(1.0, float(np.abs(S).max()))
    if S.min() < -neg_tol:
        raise io.InputError("GRM %s is not positive semi-definite on the %d matched samples: smallest eigenvalue "
                            "%.3g (tolerance -%.1g). Rebuild it (e.g. GCTA --make-grm) or use `auto`"
                            % (a.grm, len(keep_ids), S.min(), neg_tol))
    grm_min_eig = float(S.min())
    S = np.clip(S, 1e-6, None)
    miss_codes = tuple(float(x) for x in str(a.miss).split(","))
    Y = []
    names = []
    for p in a.pheno.split(","):
        # every trait column of every file; a two-column file keeps its file stem as the trait name
        Yp, hn = io.read_pheno_table(p, keep_ids, miss=miss_codes, id_mode=id_mode)
        names += [os.path.splitext(os.path.basename(p))[0]] if Yp.shape[1] == 1 else list(hn)
        Y.append(Yp)
    Y = np.column_stack(Y)
    if len(set(names)) < len(names):
        raise SystemExit("duplicate trait names across phenotype files: %s" % names)
    print("markers dropped while reading the VCF: %s" % dropped, flush=True)
    ok = np.isfinite(Y).any(1)
    if not ok.any():
        raise io.InputError(
            "no sample has a non-missing phenotype: 0 of the %d VCF/GRM samples have a value in %s "
            "(sample_id_mode %s; first VCF samples: %s). Check that the phenotype IID column uses the "
            "VCF sample names; nothing was written to %s"
            % (n, a.pheno, id_mode, ", ".join(map(str, keep_ids[:3])), a.out))
    for t_, nm_ in enumerate(names):
        nt_ = int(np.isfinite(Y[:, t_]).sum())
        if nt_ == 0:
            print("warning: trait %s has no non-missing value on the %d matched samples" % (nm_, n), flush=True)
    meta_d = dict(ids=[keep_ids[i] for i in np.where(ok)[0]], traits=names,
                  n=int(ok.sum()), m=int(m), n_grm=int(n), dropped=dropped, sample_id_mode=id_mode,
                  grm_min_eigenvalue=grm_min_eig,
                  unphased_policy="skip" if getattr(a, "skip_unphased", False) else "error",
                  vcf=os.path.abspath(a.vcf), grm=os.path.abspath(a.grm), hapdc_version=_version())
    _prep_commit(a.out, dict(
        eig=lambda p: np.savez(p, S=S, U=U),
        K=lambda p: np.save(p, K.astype(np.float32)),
        hap=lambda p: np.save(p, H.astype(np.int8)),
        traits=lambda p: np.save(p, Y[ok]),
        keep=lambda p: np.save(p, np.where(ok)[0]),
        markers=lambda p: json.dump([[list(x) for x in meta]], open(p, "w"))), meta_d)
    print("prep done: n=%d m=%d traits=%s" % (ok.sum(), m, names))
    return 0


# ---------------------------------------------------------------- scan
# ---------------------------------------------------------------- ms (primary analysis)
def _read_covar(path, ids, id_mode="auto"):
    """Header line, first column IID (or FID, IID), remaining columns numeric.
    A row with a non-numeric entry is missing; a repeated identifier is an error."""
    hdr, rows = io.read_keyed_table(path, ids, "covariate file", id_mode=id_mode)
    k = len(hdr)
    C = np.full((len(ids), k), np.nan)
    for i, p in enumerate(rows):
        if p is None:
            continue
        try:
            C[i] = [float(x) for x in p[:k]] + [np.nan] * (k - len(p[:k]))
        except ValueError:
            pass
    return C, hdr


# lambda_gc of `ms` anchor p-values is below 1 under the null (the Cauchy
# combination is conservative away from the tail) by an amount that depends on
# the reference panel, the marker density, the anchor count and the transform.
# No generic null range is built in; a condition-matched range can be supplied
# with --lambda-ref LO,HI (e.g. the central 95% of lambda_gc over null
# phenotypes scanned with the same panel and options).

_MS_CTX = {}
_BLAS_LIMIT = None


def _limit_blas(n):
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(max(1, int(n)))
    except Exception:
        return None


_ANCHOR_CTX = None


def _anchor_cpu_budget():
    """Upper bound from OS affinity and the Slurm allocation, not node size."""
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        try:
            limits.append(len(os.sched_getaffinity(0)))
        except OSError:
            pass
    for key in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        raw = os.environ.get(key, "")
        if raw.isdecimal() and int(raw) > 0:
            limits.append(int(raw))
    return max(1, min(limits))


def _validate_anchor_parallel(a):
    n = getattr(a, "anchor_jobs", 1)
    if n < 1:
        raise SystemExit("--anchor-jobs must be at least 1")
    if n == 1:
        return
    if getattr(a, "jobs", 1) != 1:
        raise SystemExit("--anchor-jobs > 1 requires --jobs 1; choose one parallel axis")
    if getattr(a, "threads", 0) not in (0, 1):
        raise SystemExit("--anchor-jobs > 1 requires --threads 1 (or the default)")
    if getattr(a, "dominance", None):
        raise SystemExit("--anchor-jobs > 1 is for the discovery scan, not --dominance")
    if a.chunk < 1:
        raise SystemExit("--chunk must be at least 1")
    import multiprocessing as mp
    if not sys.platform.startswith("linux") or "fork" not in mp.get_all_start_methods():
        raise SystemExit("--anchor-jobs > 1 requires Linux fork; use --anchor-jobs 1 on this platform")
    if mp.current_process().daemon:
        raise SystemExit("--anchor-jobs > 1 cannot start workers in a daemon process")


def _ms_anchor_block(sc, anc, ch, p, cols, lo, hi):
    """One unchanged numerical batch; always references the whole chromosome."""
    from . import ms as M
    rows = []
    r = M.ms_scan(sc, anc, which=range(lo, hi), variants=("M",), nadd=True, nadds=False,
                  components=True)
    for k, i in enumerate(r["which"]):
        a0, e0, _ = anc[i]; bu = r["best_unit"]["M"][k]
        bs = str(r["best_scale"]["M"][k])
        # Row layout (ROW_*): chrom, start_bp, end_bp, n_markers, P (statistic
        # M), lead_scale, lead_unit_start, lead_unit_end, P_nonadditive,
        # first_marker, last_marker (0-based indices into the prep marker
        # list: the anchor identity, unique even when markers share a bp
        # position), testable (0 = no unit of the anchor could be tested),
        # then (0.7.2) lead_component and the component-only anchor
        # p-values P_SNP, P_A_joint, P_CELL_F, P_SACAT, P_NADD_F, P_MODEMAX
        # (descriptive; see ms.ms_scan(components=True)).
        rows.append((ch, int(p[a0]), int(p[e0 - 1]), e0 - a0, _pfloor(float(r["P_MS"]["M"][k, 0])),
                     bs, int(p[bu[0]]), int(p[max(bu[1] - 1, 0)]),
                     _pfloor(float(r["P_NADD"][k, 0])), int(cols[a0]), int(cols[e0 - 1]), int(bs != "none"),
                     str(r["lead_component"][k]))
                    + tuple(_pfloor(float(r["P_COMP"][q][k])) for q in M.COMP_LABELS))
    return rows


def _anchor_worker(bounds):
    return _ms_anchor_block(*_ANCHOR_CTX, *bounds)


def _parallel_anchor_rows(sc, anc, ch, p, cols, a):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    # Mandatory for this fast path: cap already-loaded native BLAS *before fork*.
    from threadpoolctl import threadpool_limits
    global _ANCHOR_CTX
    ranges = [(lo, min(lo + a.chunk, len(anc))) for lo in range(0, len(anc), a.chunk)]
    workers = min(a.anchor_jobs, len(ranges), _anchor_cpu_budget())
    print("chr %s: %d anchor batch(es), %d worker(s), 1 BLAS thread/worker, chunk=%d" %
          (ch, len(ranges), workers, a.chunk), file=sys.stderr, flush=True)
    if workers == 0:
        return []
    with threadpool_limits(limits=1):
        if workers == 1:
            return [r for lo, hi in ranges for r in _ms_anchor_block(sc, anc, ch, p, cols, lo, hi)]
        # Only small index pairs and result rows travel through the queue.
        # Fork inherits the full Scan (including LOCO/covariates), anchors and
        # coordinates copy-on-write. Per-worker rotation caches remain private.
        _ANCHOR_CTX = (sc, anc, ch, p, cols)
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
                # map yields submission order, regardless of completion order;
                # raises for both Python exceptions and an abruptly exited worker.
                return [row for batch in pool.map(_anchor_worker, ranges, chunksize=1) for row in batch]
        finally:
            _ANCHOR_CTX = None


def _ms_chrom(ch):
    """Scan one chromosome; reads shared inputs from _MS_CTX (fork-inherited)."""
    from . import ms as M
    g = _MS_CTX; a = g["a"]
    lim = None
    if g.get("blas"):
        try:
            from threadpoolctl import threadpool_limits
            lim = threadpool_limits(g["blas"])
        except Exception:
            lim = None
    cols = np.where(g["chrom"] == ch)[0]
    # (cols indexes the genome-wide marker list of prep)
    # read only this chromosome's columns from the memory-mapped haplotypes
    blk = np.asarray(g["Hall"][:, cols[0]:cols[-1] + 1])
    H = np.ascontiguousarray(blk[g["hrow"]][:, cols - cols[0]])
    p = g["pos"][cols]
    bl = core.ld_blocks(H, p, dmin=a.ld_dmin, max_span=a.ld_maxspan, min_mk=2,
                        hap_cover=a.ld_hapcover, minf=a.minf)["blocks"]
    cov = np.zeros(len(cols), bool); units = []
    for s_, e_ in bl:
        units.append((int(s_), int(e_))); cov[s_:e_] = True
    units += [(int(j), int(j) + 1) for j in np.where(~cov)[0]]; units.sort()
    anc = M.anchors(units, a.anchor_min)
    meta = [g["markers"][j] for j in cols]
    U_, S_ = g["U"], g["S"]
    kd = g.get("kern")
    if kd is not None and kd["loco"]:
        # LOCO: genome-wide sums minus this chromosome's own contribution
        from . import kernels as KR
        has_dom = kd["D"] is not None
        A_c, m_c, D_c, dd_c = KR._contrib(H, cols, kd["thin"], kd["maf"], dominance=has_dom)
        D_tot = None if not has_dom else kd["D"] - D_c
        KA, KD = KR.from_sums(kd["A"] - A_c, kd["m"] - m_c, D_tot,
                              0.0 if not has_dom else kd["dden"] - dd_c)
        S_, U_ = KR.eig(KR.combine(KA, KD, kd["rho"]))
    sc = scan.Scan(H, meta, U_, S_, g["yt"], minf=a.minf, minc=a.minc, covar=g["C"],
                   covar_policy="error")
    extra = tuple(g.get("extra", ()))
    dom = g.get("dom")
    if dom is not None:
        from . import lrd as LR
        recs = LR.chrom_records(sc, anc, cols, dom["loci"].get(ch, []), dom["B"], a.seed, pos=p)
        return ch, recs, len(cols), len(anc)
    if getattr(a, "anchor_jobs", 1) > 1:
        rows = _parallel_anchor_rows(sc, anc, ch, p, cols, a)
    else:
        rows = []
        for lo in range(0, len(anc), a.chunk):
            rows.extend(_ms_anchor_block(sc, anc, ch, p, cols, lo, min(lo + a.chunk, len(anc))))
    return ch, rows, len(cols), len(anc)


def _sha256_file(path, bs=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def _check_table_hash(path, summ, sp, who):
    """0.7.1: an anchor table must be byte-identical to the one its summary was
    written with (anchors_sha256); an edited, re-rounded or swapped table is
    refused instead of being merged or used to define loci."""
    want = summ.get("anchors_sha256")
    if not want:
        raise SystemExit("%s: %s has no anchors_sha256; it was not written by hapdc >= 0.7.1, re-run `hapdc ms`"
                         % (who, sp))
    got = _sha256_file(path)
    if got != want:
        raise SystemExit("%s: %s is not the table recorded in %s (SHA-256 differs); the table was edited "
                         "after it was written, or the summary belongs to another table" % (who, path, sp))


def _pfloor(x):
    """p-values are written >= the smallest positive double (never exactly 0),
    so every reader can take logarithms and ratios (0.7.1, H18)."""
    t = float(np.finfo(float).tiny)
    return t if (np.isfinite(x) and 0.0 <= x < t) else x


def _chrom_key(c):
    c = str(c)
    return c[3:] if c[:3].lower() == "chr" else c


def _select_chroms(present, wanted):
    """Chromosomes of the data named by --chrom; "1" and "chr1" name the same one.
    A name that matches nothing is an error (an empty scan is never silent)."""
    present = [str(c) for c in present]
    keys = {}
    for c in present:
        keys.setdefault(_chrom_key(c), []).append(c)
    amb = [k for k, v in keys.items() if len(v) > 1]
    if amb:
        # checked for every scan, not only with --chrom (0.7.1, C05): "1" and
        # "chr1" in one data set would be two chromosomes for the scan but one
        # for merge and --dominance
        raise SystemExit("chromosome names %s differ only by a 'chr' prefix in the data; rename them consistently"
                         % [keys[k] for k in amb])
    if wanted is None:
        return present
    w = [x.strip() for x in str(wanted).split(",") if x.strip()]
    miss = [x for x in w if _chrom_key(x) not in keys]
    if miss:
        raise SystemExit("--chrom %s: not in the data (chromosomes: %s)" % (",".join(miss), ",".join(present)))
    sel = {keys[_chrom_key(x)][0] for x in w}
    return [c for c in present if c in sel]


def _check_trait(y, q, name, X=None):
    """Refuse a trait that cannot be analysed: no variation, too few samples for
    the fixed effects, non-finite values, or (with the fixed-effect design X) a
    phenotype that the fixed effects explain completely (core.AnalysisFailed)."""
    y = np.asarray(y, float)
    if len(y) == 0:
        raise core.AnalysisFailed("trait %s: no samples with a phenotype" % name)
    if not np.isfinite(y).all():
        raise core.AnalysisFailed("trait %s: non-finite phenotype values" % name)
    if np.ptp(y) == 0:
        raise core.AnalysisFailed("trait %s: phenotype has no variation in the %d analysed samples (all %g)"
                                  % (name, len(y), y[0]))
    if len(y) - q < 2:
        raise core.AnalysisFailed("trait %s: no residual degrees of freedom (n=%d, %d fixed effects)"
                                  % (name, len(y), q))
    if X is not None:
        # 0.7.1 (H16): a phenotype that is (numerically) a linear function of
        # the covariates leaves only rounding noise after the fixed effects;
        # the unit tests then compare rounding errors and are not interpretable.
        X = np.asarray(X, float).reshape(len(y), -1)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        rss = float(((y - X @ beta) ** 2).sum()); tss = float(((y - y.mean()) ** 2).sum())
        if tss <= 0 or rss <= 1e-8 * tss:
            raise core.AnalysisFailed("trait %s: the covariates explain the phenotype completely (residual "
                                      "sum of squares %.3g of total %.3g); nothing is left to associate"
                                      % (name, rss, tss))


EXIT_FAILED = 2


def cmd_ms(a):
    """Multi-scale anchor scan; a trait that cannot be analysed is recorded as
    FAILED (summary.json status, no anchor table) and gives exit status 2."""
    try:
        return _cmd_ms(a)
    except core.AnalysisFailed as e:
        tname = getattr(a, "_tname", None) or a.trait_name or str(a.trait)
        out = _mkout(a.out)
        json.dump(dict(trait=tname, status="FAILED", reason=str(e), n_sig=None, lambda_gc=None,
                       provenance=_provenance(a, [os.path.join(a.data, "meta.json")], roles=["prep"])),
                  open(os.path.join(out, "%s.summary.json" % tname), "w"), indent=1)
        stale = os.path.join(out, "%s.anchors.tsv" % tname)
        if os.path.exists(stale):
            os.replace(stale, stale + ".stale")
        print("FAILED: %s" % e, file=sys.stderr, flush=True)
        print("ms FAILED: trait %s -> %s" % (tname, os.path.join(out, "%s.summary.json" % tname)), flush=True)
        return EXIT_FAILED


STATISTIC = "M"
ALPHA = 0.05
ANCHOR_COLS = ("chrom", "start_bp", "end_bp", "n_markers", "P", "lead_scale", "lead_unit_start", "lead_unit_end",
               "P_nonadditive", "sig_bonf", "first_marker", "last_marker", "testable",
               # 0.7.2: which test carries the anchor (descriptive, never thresholded)
               "lead_component", "P_SNP", "P_A_joint", "P_CELL_F", "P_SACAT", "P_NADD_F", "P_MODEMAX")


def _parse_variants(txt):
    """hapdc 0.7.1 computes one anchor statistic, M (column P). The earlier
    statistic D and the research variants L, LM, LD, X and Y are no longer
    available: M was the more powerful statistic on the benchmark, and a
    second user-visible statistic invites choosing the statistic after seeing
    the results."""
    v = [x.strip() for x in str(txt or STATISTIC).split(",") if x.strip()]
    bad = [x for x in v if x != STATISTIC]
    if bad:
        raise SystemExit("--variants %s: hapdc %s computes only the anchor statistic M (column P); D and the "
                         "research variants L, LM, LD, X, Y were removed in 0.7.1" % (",".join(bad), _version()))
    return ()


def _version():
    from . import __version__
    return __version__


PREP_FILES = ("meta.json", "markers.json", "hap.npy", "traits.npy", "K_keep.npy", "keep.npy")
# options that change anchor definitions or p-values; --chrom, --n-tests,
# --jobs, --threads, --chunk and the --dominance-* options do not
FP_OPTIONS = ("transform", "anchor_min", "ld_dmin", "ld_maxspan", "ld_hapcover", "minf", "minc",
              "covar_rank", "kernel", "loco", "kernel_thin", "kernel_maf", "kernel_power")


def _fingerprint(a, idx, y, cnames):
    """Identity of one `ms` analysis (0.7.1, L06/F6): prep files, the analysed
    phenotype values, covariates and every option that changes anchors or
    p-values. Two anchor tables can be merged, and an anchor table can feed
    --dominance, only when their fingerprints are identical."""
    import hashlib
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(idx, np.int64).tobytes())
    h.update(np.ascontiguousarray(np.asarray(y, float)[idx], np.float64).tobytes())
    fp = dict(hapdc_version=_version(), statistic=STATISTIC,
              prep_md5={f: _md5(os.path.join(a.data, f)) for f in PREP_FILES},
              trait_values_sha256=h.hexdigest(), covar_md5=(_md5(a.covar) if a.covar else None),
              covariates_used=list(cnames), options={k: getattr(a, k, None) for k in FP_OPTIONS})
    return json.loads(json.dumps(fp))


def _fp_diff(f1, f2):
    """Keys (dotted) on which two fingerprints differ."""
    out = []
    for k in sorted(set(f1) | set(f2)):
        v1, v2 = f1.get(k), f2.get(k)
        if isinstance(v1, dict) and isinstance(v2, dict):
            out += ["%s.%s" % (k, s) for s in _fp_diff(v1, v2)]
        elif v1 != v2:
            out.append(k)
    return out


def _build_kernels(a, Hall, hrow, chrom, idx, C, y):
    """Null-model kernels from the phased haplotypes (kernels.py): additive (A) or
    additive + dominance (AD, rho by profile REML on the genome-wide kernels),
    optionally leave-one-chromosome-out (sums minus the tested chromosome)."""
    from . import kernels as KR
    thin, maf = int(a.kernel_thin), float(a.kernel_maf)
    kind = "A" if a.kernel in ("prep", "A") else "AD"
    n = len(idx)
    # 0.7.13 (H22): only accumulate the dominance sums when a dominance kernel
    # was asked for. A data set whose dominance kernel has no variation (every
    # individual homozygous, allele frequency 1/2: the dominance deviation is
    # -1/2 whatever the genotype) used to abort `--kernel A` from a kernel that
    # run never used.
    use_dom = kind == "AD"
    A = np.zeros((n, n)); D = np.zeros((n, n)) if use_dom else None; m = 0; dden = 0.0
    for ch in dict.fromkeys(chrom.tolist()):
        cols = np.where(chrom == ch)[0]
        blk = np.asarray(Hall[:, cols[0]:cols[-1] + 1])
        H = np.ascontiguousarray(blk[hrow][:, cols - cols[0]])
        a_, m_, d_, dd_ = KR._contrib(H, cols, thin, maf, dominance=use_dom)
        A += a_; m += m_; dden += dd_
        if d_ is not None:
            D += d_
    if m < 1:
        raise io.InputError("--kernel %s: no marker passes --kernel-thin %d and --kernel-maf %g" % (kind, thin, maf))
    KA, KD = KR.from_sums(A, m, D, dden)
    rho, rho_hat, lrt, ci, flat = 0.0, None, 0.0, None, False
    if kind == "AD":
        # 0.7.1 (H17): the dominance share is identifiable only when the
        # dominance kernel differs from the additive one; with very few markers
        # (or one) the two coincide and any rho fits equally well.
        # 0.7.12 (H19): decided by the rank and geometry of the kernel pair
        # (kernels.identifiability), not by their off-diagonal correlation. With
        # one marker the correlation is itself near zero, so 0.7.1's |r| > 0.999
        # test let a single-marker panel print rho = 1.000 with LRT 0.00 instead
        # of refusing, and with a handful of markers rho landed on an arbitrary
        # interior grid value that moved with the seed.
        idf = KR.identifiability(KA, KD)
        if not idf["ok"]:
            raise io.InputError("--kernel AD: the dominance share rho is not identifiable: %s. "
                                "Use --kernel A, more markers (smaller --kernel-thin) or the prep GRM"
                                % idf["reason"])
        yy = y[idx].astype(float)
        if a.transform == "int" and len(np.unique(yy)) > 2:
            from scipy.stats import rankdata, norm
            yy = norm.ppf((rankdata(yy) - 0.375) / (len(yy) + 0.25))
        X = (np.ones((n, 1)) if C is None else
             np.column_stack([np.ones(n), core.standardize_covariates(C[idx])[0]]))
        fr = KR.fit_rho(KA, KD, yy, X)
        rho_hat, lrt, flat = fr["rho_hat"], fr["lrt"], fr["flat"]
        ci = (fr["ci_lo"], fr["ci_hi"])
        # 0.7.13 (H23): "not estimated" is decided by whether the 95 % profile
        # likelihood interval covers [0, 1], not by span = 2 (max - min) of the
        # profile nll, which is also large when the profile is steep and the
        # optimum sits at a boundary -- the case that still printed a bare point
        # estimate. When rho is not estimated the scan runs on the additive
        # kernel: no value of rho is supported over any other.
        rho = 0.0 if flat else rho_hat
    S, U = KR.eig(KR.combine(KA, KD, rho))
    line = ("null kernel %s%s: %d markers (thin %d, maf > %g)"
            % (kind, " LOCO" if a.loco else "", m, thin, maf))
    if kind == "AD" and flat:
        line += (" -- dominance share rho=NA (LRT %.2f): the profile likelihood is flat over "
                 "[0, 1] (95%% profile-likelihood interval [%.2f, %.2f]); rho is not estimated "
                 "from these data, the additive kernel is used" % (lrt, ci[0], ci[1]))
    elif kind == "AD":
        line += (" -- dominance share rho=%.3f (LRT %.2f), 95%% profile-likelihood interval "
                 "[%.3f, %.3f]" % (rho, lrt, ci[0], ci[1]))
    print(line, flush=True)
    if kind == "AD" and flat:
        print("warning: DominanceShareUnestimated -- the dominance share rho is not estimated from "
              "these data (95% profile-likelihood interval covers [0, 1]); the scan uses the "
              "additive kernel (rho = 0)", flush=True)
    return dict(kind=kind, loco=bool(a.loco), A=A, m=m, D=D, dden=dden, rho=rho, rho_lrt=lrt,
                rho_hat=rho_hat, rho_estimated=not flat, rho_ci=ci,
                rho_report=None if flat else rho, thin=thin, maf=maf, S=S, U=U)


def _cmd_ms(a):
    """Multi-scale anchor scan with anchor statistic M; Bonferroni over anchors."""
    _validate_anchor_parallel(a)
    from . import ms as M
    import time
    out = _mkout(a.out)
    meta_j, arr, pins = _snapshot_prep(a.data)
    _PINNED.clear()
    _PINNED.update({_pin_key(p): v for p, v in pins.items()})
    try:
        _race_point("loaded", a.data)
        return _cmd_ms_run(a, out, meta_j, arr, M, time)
    finally:
        _PINNED.clear()


def _cmd_ms_run(a, out, meta_j, arr, M, time):
    ids = meta_j["ids"]
    io.check_unique(ids, "prep %s" % os.path.join(a.data, "meta.json"))
    Hall, Y, K, keep_rows, markers = arr["Hall"], arr["Y"], arr["K"], arr["keep_rows"], arr["markers"]
    _check_prep_shapes(a.data, meta_j, Hall, Y, K, keep_rows, markers)
    _check_trait_index(a.trait, Y, meta_j)
    y = np.asarray(Y[:, a.trait], float)
    C = None
    cnames = []
    if a.covar:
        C, cnames = _read_covar(a.covar, ids, id_mode=meta_j.get("sample_id_mode", "auto"))
        print("covariates:", cnames, flush=True)
    ok = np.isfinite(y) & (np.isfinite(C).all(1) if C is not None else True)
    idx = np.where(ok)[0]
    covar_dropped = []
    covar_info = None
    if C is not None:
        # Rank check of [intercept, covariates] on the samples actually analysed,
        # before any REML fit: a constant column (e.g. a level that became
        # constant after removing missing phenotypes, or a user-supplied
        # intercept) or a duplicated / linearly dependent column is dropped
        # (--covar-rank drop, default) or rejected (--covar-rank error).
        # The intercept is kept on its own; the covariates are centred and
        # scaled before the decision (core.check_fixed_effects), so shifting a
        # covariate by a constant or changing its units changes nothing.
        Ck, kn, covar_dropped, covar_info = core.check_fixed_effects(
            C[idx], len(idx), names=cnames, policy=a.covar_rank, return_info=True)
        for d_ in covar_dropped:
            print("covariate %s dropped before REML: %s" % (d_["name"], d_["reason"]), flush=True)
        if Ck is None:
            print("covariates: none left after the rank check; intercept only", flush=True)
            C = None
        else:
            C = np.full((len(ids), Ck.shape[1]), np.nan); C[idx] = Ck
        cnames = kn
    K = K[np.ix_(keep_rows, keep_rows)][np.ix_(idx, idx)]
    S, U = np.linalg.eigh(K)
    S = np.clip(S, 1e-6, None)
    hrow = np.sort(np.concatenate([2 * keep_rows[idx], 2 * keep_rows[idx] + 1]))
    chrom = np.array([str(x[0]) for x in markers]); pos = np.array([int(x[2]) for x in markers])
    chroms = _select_chroms(list(dict.fromkeys(chrom.tolist())), a.chrom)
    extra = _parse_variants(getattr(a, "variants", STATISTIC))
    if a.n_tests is not None and a.n_tests < 1:
        raise SystemExit("--n-tests must be a positive integer (got %d)" % a.n_tests)
    for nm_, v_ in (("--chunk", a.chunk), ("--anchor-min", a.anchor_min), ("--minc", a.minc), ("--kernel-thin", a.kernel_thin)):
        if v_ < 1:
            raise SystemExit("%s must be >= 1 (got %d)" % (nm_, v_))
    if not 0 < a.minf < 0.5:
        raise SystemExit("--minf must lie in (0, 0.5) (got %g)" % a.minf)
    dom = None
    if getattr(a, "dominance", None):
        if not 0.0 < float(a.dominance_fdr) < 1.0:
            raise SystemExit("--dominance-fdr %g: the Benjamini-Hochberg level must lie strictly between 0 "
                             "and 1" % a.dominance_fdr)
        from . import lrd as LR
        st = a.dominance_stat
        if st != STATISTIC:
            raise SystemExit("--dominance-stat %s: loci are defined by the anchor statistic M only (0.7.1)" % st)
        loci, dom_summ = LR.select_loci(a.dominance, a.dominance_gap)
        byc = {}
        for L in loci:
            byc.setdefault(L["chrom"], []).append(L)
        keyset = {_chrom_key(c) for c in byc}
        chroms = [c for c in chroms if _chrom_key(c) in keyset]
        byc = {c: byc[next(k for k in byc if _chrom_key(k) == _chrom_key(c))] for c in chroms}
        n_run = sum(len(v) for v in byc.values())
        dom = dict(loci=byc, stat=st, B=int(a.dominance_boot), n=n_run, n_table=len(loci), summary=dom_summ,
                   chroms=[str(c) for c in chroms],
                   chroms_skipped=sorted({str(L["chrom"]) for L in loci} - {str(L["chrom"]) for v in byc.values() for L in v}))
        print("dominance mode: %d loci significant for %s in %s (merge gap %d bp); %d on the %d "
              "chromosome(s) of this run" % (len(loci), st, a.dominance, a.dominance_gap, n_run, len(chroms)), flush=True)
    kern = None
    kinfo = dict(kernel="prep", loco=False)
    if getattr(a, "loco", False) and getattr(a, "kernel", "prep") == "prep":
        # 0.7.1 (H11/A4): --loco used to switch the prep GRM silently to the
        # haplotype kernel A; the kernel is now always the one requested
        raise SystemExit("--loco needs --kernel A or --kernel AD (the prep GRM cannot be split by chromosome)")
    if getattr(a, "loco", False) and getattr(a, "kernel_power", "1") == "auto":
        raise SystemExit("--kernel-power auto cannot be combined with --loco (the per-chromosome kernels are "
                         "not raised to the selected power)")
    if getattr(a, "kernel", "prep") != "prep":
        kern = _build_kernels(a, Hall, hrow, chrom, idx, C, y)
        # rho_report is None when the interval covers [0, 1]: the scan still runs
        # on the additive kernel, but the summary must not claim an estimate.
        kinfo = dict(kernel=kern["kind"], loco=kern["loco"], rho=kern["rho_report"],
                     rho_lrt=kern["rho_lrt"], rho_estimated=kern["rho_estimated"],
                     rho_ci=(None if kern["rho_ci"] is None else [float(kern["rho_ci"][0]),
                                                                  float(kern["rho_ci"][1])]),
                     thin=kern["thin"], maf=kern["maf"], n_markers_kernel=int(kern["m"]))
        S, U = kern.pop("S"), kern.pop("U")
    tname = a.trait_name or meta_j["traits"][a.trait]
    a._tname = tname
    print("trait %s: n=%d of %d, chromosomes %s" % (tname, len(idx), len(ids), chroms), flush=True)
    yt = y[idx].copy()
    if a.transform == "int" and len(np.unique(yt)) > 2:
        # Rank-based inverse normal transformation (Blom offsets). The
        # diplotype-cell F test compares means of small cells, and a single
        # extreme phenotype in a small cell inflates false positives on the
        # raw scale; INT is therefore the default for quantitative traits.
        from scipy.stats import rankdata, norm
        yt = norm.ppf((rankdata(yt) - 0.375) / (len(yt) + 0.25))
        print("phenotype: rank-based inverse normal transformation applied", flush=True)
    else:
        print("phenotype: analysed on the original scale", flush=True)
    # Kernel diagnostic: REML profile over spectral powers K^g. A large
    # likelihood-ratio statistic flags a relationship matrix that does not fit
    # the phenotypic covariance (e.g. near-Mendelian loci or breed structure);
    # the scan's anchor p-values are then not calibrated. With --kernel-power auto
    # the selected K^g is used (sensitivity analysis; it can absorb
    # population-differentiated loci into the random effect).
    q_fix = 1 + (0 if C is None else C.shape[1])
    Xk = (np.ones(len(idx)) if C is None else
          np.column_stack([np.ones(len(idx)), core.standardize_covariates(C[idx])[0]]))
    # residual check on the original scale and on the analysed scale (H16)
    _check_trait(y[idx], q_fix, tname, X=Xk)
    _check_trait(yt, q_fix, tname, X=Xk)
    fp = _fingerprint(a, idx, y, cnames)
    if dom is not None:
        dif = _fp_diff(fp, dom["summary"]["fingerprint"])
        if dif:
            raise SystemExit("--dominance: %s was produced by a different analysis (differs in: %s); "
                             "the anchor table must come from the same data, phenotype, covariates and options"
                             % (a.dominance, ", ".join(dif)))
    kp_sel, kp_lrt, _tab = core.kernel_power(U.T @ yt, S, U.T @ Xk)
    if not np.isfinite(kp_lrt):
        raise core.AnalysisFailed("kernel diagnostic is not finite")
    kp_g = 1.0
    print("kernel diagnostic: REML-best g=%.2f, LRT vs g=1 = %.2f" % (max(_tab, key=lambda t: t[1])[0], kp_lrt), flush=True)
    if getattr(a, "kernel_power", "1") == "auto" and kp_sel != 1.0:
        kp_g = kp_sel
        S = S ** kp_g; S = S / S.mean()
    rows = []
    t0 = time.time()
    ctx = dict(Hall=Hall, hrow=hrow, chrom=chrom, pos=pos, markers=markers, U=U, S=S, yt=yt,
               C=C[idx] if C is not None else None, a=a, extra=extra, kern=kern, dom=dom)
    if dom is not None and not chroms:
        print("dominance mode: no significant loci; nothing to characterise", flush=True)
    jobs = max(1, min(int(getattr(a, "jobs", 1) or 1), len(chroms)))
    # cli.main may be called repeatedly; do not inherit a previous call's BLAS limit.
    _MS_CTX.clear()
    if jobs == 1:
        _MS_CTX.update(ctx)
        for ch in chroms:
            ch_, rr, nm, na = _ms_chrom(ch)
            rows += rr
            print("chr %s: %d markers, %d anchors, %.0fs" % (ch_, nm, na, time.time() - t0), flush=True)
    else:
        # chromosomes in parallel (fork); 1 BLAS thread per worker unless --threads
        import multiprocessing as mp
        _MS_CTX.update(ctx)
        _MS_CTX["blas"] = a.threads if a.threads else 1
        order = sorted(chroms, key=lambda c: -int((chrom == c).sum()))
        res = {}
        with mp.get_context("fork").Pool(jobs) as pool:
            for ch_, rr, nm, na in pool.imap_unordered(_ms_chrom, order):
                res[ch_] = rr
                print("chr %s: %d markers, %d anchors, %.0fs" % (ch_, nm, na, time.time() - t0), flush=True)
        for ch in chroms:
            rows += res[ch]
    if dom is not None:
        return _write_dominance(a, out, tname, rows, dom)
    NA = len(rows)
    if NA == 0:
        raise core.AnalysisFailed("no anchors on the scanned chromosome(s) (anchor-min %d)" % a.anchor_min)
    nonfin = [r_ for r_ in rows if not np.isfinite(r_[4])]
    if nonfin:
        raise core.AnalysisFailed("%d of %d anchor p-values are not finite (first: %s:%d-%d)"
                                  % (len(nonfin), NA, nonfin[0][0], nonfin[0][1], nonfin[0][2]))
    n_untestable = sum(1 for r_ in rows if not r_[11])
    if n_untestable == NA:
        # 0.7.1 (H15): a scan in which no anchor has a testable haplotype unit
        # is not a negative result
        raise core.AnalysisFailed("none of the %d anchors has a testable unit: no marker or haplotype unit "
                                  "varies after the fixed effects with >= 2 classes passing --minf %g and "
                                  "--minc %d" % (NA, a.minf, a.minc))
    if a.n_tests is not None and a.n_tests < NA:
        raise SystemExit("--n-tests %d is smaller than the %d anchors scanned in this run; it must be the "
                         "genome-wide anchor count" % (a.n_tests, NA))
    n_tests = int(a.n_tests) if a.n_tests else NA
    if a.chrom is not None and not a.n_tests:
        print("WARNING: --chrom scans a subset; the Bonferroni threshold below uses only its %d anchors. "
              "For a genome-wide threshold pass --n-tests <genome-wide anchor count>, or combine the "
              "per-chromosome tables with `hapdc merge`." % NA, flush=True)
    thr = ALPHA / n_tests
    _lam = float(core.lambda_gc(np.array([r_[4] for r_ in rows if r_[11]])))
    lam_ref = None
    if a.lambda_ref:
        lam_ref = tuple(float(x) for x in a.lambda_ref.split(","))
        if len(lam_ref) != 2 or not lam_ref[0] < lam_ref[1]:
            raise SystemExit("--lambda-ref expects LO,HI with LO < HI")
    print("lambda_gc of testable anchor p-values = %.3f. Under the null this is below 1 by an amount that depends "
          "on the panel, marker density, anchor count and transform; it is descriptive, not a calibration "
          "test (use a permutation threshold to check calibration)." % _lam, flush=True)
    if lam_ref is not None:
        print("lambda_gc %.3f is %s the user-supplied reference range %.3f-%.3f"
              % (_lam, "inside" if lam_ref[0] <= _lam <= lam_ref[1] else "OUTSIDE", lam_ref[0], lam_ref[1]),
              flush=True)
    if n_untestable:
        print("%d of %d anchors have no testable unit (P = 1, lead_scale none, testable 0); they are kept "
              "in the Bonferroni family" % (n_untestable, NA), flush=True)
    path = os.path.join(out, "%s.anchors.tsv" % tname)
    n_sig = int(sum(r_[4] < thr for r_ in rows))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="\n") as f:
        f.write("\t".join(ANCHOR_COLS) + "\n")
        for rw in rows:
            # 17 significant digits: the table round-trips to the in-memory
            # double, so `merge` and any reader reach the same decisions.
            f.write("%s\t%d\t%d\t%d\t%.17g\t%s\t%d\t%d\t%.17g\t%d\t%d\t%d\t%d\t%s" % (rw[:9] + (int(rw[4] < thr),) + rw[9:13])
                    + "".join("\t%.17g" % x for x in rw[13:]) + "\n")
    os.replace(tmp, path)
    sjs = os.path.join(out, "%s.summary.json" % tname)
    json.dump(dict(trait=tname, status="completed", statistic=STATISTIC, hapdc_version=_version(),
                   anchors_sha256=_sha256_file(path),
                   n=int(len(idx)), n_anchors=NA, n_anchors_untestable=n_untestable,
                   n_tests_bonf=n_tests, alpha=ALPHA, chrom=a.chrom, chromosomes=[str(c) for c in chroms],
                   threshold_bonf=thr, n_sig=n_sig,
                   lead_component_sig={c_: int(sum(1 for r_ in rows if r_[4] < thr and r_[12] == c_))
                                       for c_ in ("SNP",) + M.COMPONENTS},
                   lambda_gc=_lam, lambda_ref=(list(lam_ref) if lam_ref is not None else None),
                   anchor_min=a.anchor_min,
                   kernel_power=kp_g, kernel_power_lrt=kp_lrt, kernel_power_best=float(max(_tab, key=lambda t: t[1])[0]),
                   ld_dmin=a.ld_dmin, ld_maxspan=a.ld_maxspan, ld_hapcover=a.ld_hapcover, minf=a.minf, minc=a.minc,
                   covar=a.covar, covariates_used=cnames, covariates_dropped=covar_dropped,
                   covariate_transform=covar_info,
                   covar_rank_policy=a.covar_rank, transform=("int" if (a.transform == "int" and len(np.unique(y[idx])) > 2) else "none"),
                   kernel_power_option=a.kernel_power, n_tests_source=("--n-tests" if a.n_tests else "anchors scanned"),
                   elapsed_s=round(time.time() - t0, 1),
                   null_kernel=kinfo, fingerprint=fp,
                   provenance=_provenance(a, [os.path.join(a.data, f) for f in PREP_FILES]
                                          + ([a.covar] if a.covar else []),
                                          roles=["prep"] * len(PREP_FILES) + (["covar"] if a.covar else []))),
              open(sjs + ".tmp", "w"), indent=1)
    os.replace(sjs + ".tmp", sjs)
    print("ms done: %d anchors, threshold %.3g, %d significant -> %s" % (NA, thr, n_sig, path))
    return 0


def _write_dominance(a, out, tname, recs, dom):
    """OUT/<trait>.dominance.tsv (+ .dominance.json): one row per locus."""
    from . import lrd as LR
    recs = sorted(recs, key=lambda r: (_chrom_key(r["chrom"]), r["lead_start"]))
    bad = [r for r in recs if not r.get("reproduced", False)]
    good = [r for r in recs if r.get("reproduced", False)]
    # 0.7.4: q_DOM1 and the non-additivity call are BH over a family of loci;
    # a run that covers only some chromosomes of the anchor table has a partial
    # family and writes no calls (combine the runs with `hapdc dominance-merge`)
    joint = int(dom["n"]) == int(dom.get("n_table", dom["n"]))
    rows = LR.finish(good, dom["B"], a.dominance_fdr, joint=joint) + LR.diagnostic_rows(bad)
    n_done = len(recs)
    if n_done != dom["n"]:
        raise SystemExit("dominance: %d targets on the chromosomes of this run but %d records" % (dom["n"], n_done))
    path = os.path.join(out, "%s.dominance.tsv" % tname)
    with open(path, "w") as f:
        f.write("\t".join(LR.COLS) + "\n")
        for rw in rows:
            f.write("\t".join(_fmt_cell(v, _c in EXACT_CELLS) if isinstance(v, float) else ("" if v is None else str(v))
                              for _c, v in zip(LR.COLS, rw)) + "\n")
    ci = LR.COLS.index
    raw = [dict(locus=_jnum(r.get("locus")), chrom=str(r.get("chrom")), lead_start=_jnum(r.get("lead_start")),
                **{k_: _jnum(r.get("primary", {}).get(k_)) for k_ in LR.RAW_KEYS}) for r in good]
    nadd = sum(1 for rw in rows[:len(good)] if rw[ci("nonadditive")] == 1)
    modes, modes_pe = {}, {}
    for rw in rows[:len(good)]:
        if rw[ci("mode_resolved")]:
            modes[rw[ci("mode_resolved")]] = modes.get(rw[ci("mode_resolved")], 0) + 1
        if rw[ci("mode_point_estimate")]:
            modes_pe[rw[ci("mode_point_estimate")]] = modes_pe.get(rw[ci("mode_point_estimate")], 0) + 1
    json.dump(dict(trait=tname, anchors_table=a.dominance, statistic=dom["stat"], merge_gap_bp=a.dominance_gap,
                   n_loci_in_table=dom.get("n_table", dom["n"]), n_loci=dom["n"],
                   chromosomes_run=dom.get("chroms"), chromosomes_not_run=dom.get("chroms_skipped", []),
                   n_reproduced=len(good), n_not_reproduced=len(bad),
                   bootstrap=dom["B"], seed=a.seed, fdr=a.dominance_fdr,
                   bh_scope=LR.BH_SCOPE_ALL if joint else LR.BH_SCOPE_PARTIAL,
                   bh_n=(rows[0][ci("bh_n")] if (joint and good) else None),
                   n_nonadditive=nadd if joint else None, modes_resolved=modes, modes_point_estimate=modes_pe,
                   anchors_table_sha256=(dom.get("summary") or {}).get("anchors_sha256"),
                   dominance_tsv_sha256=_sha256_file(path), raw_primary=raw, n_bad_loci=len(bad),
                   bad_loci=[dict(locus=_jnum(r.get("locus")), chrom=str(r.get("chrom")), lead_start=_jnum(r.get("lead_start")))
                             for r in bad],
                   lrd_version=_version(), split_agree_min=LR.SPLIT_AGREE_MIN, minc_plug=LR.MINC_PLUG,
                   mode_rule=LR.MODE_TABLE,
                   note="Characterises loci detected by the detection statistic; adds no detections. "
                        "Loci whose lead p-values were not reproduced (different data or options) are listed "
                        "last with diagnostics only (no q-value, call, k or mode) and excluded from the BH "
                        "correction. n_loci counts the targets on the chromosomes of this run; n_loci_in_table "
                        "counts all loci of the anchor table.",
                   provenance=_provenance(a, [os.path.join(a.data, "meta.json"), a.dominance], roles=["prep", "anchors"])),
              open(os.path.join(out, "%s.dominance.json" % tname), "w"), indent=1)
    if joint:
        print("dominance done: %d loci (%d reproduced), %d non-additive at BH %.2g -> %s"
              % (dom["n"], len(good), nadd, a.dominance_fdr, path), flush=True)
    else:
        print("dominance done: %d of the %d loci of the anchor table (%d reproduced) -> %s; no BH calls written "
              "(partial family): combine all runs with `hapdc dominance-merge`"
              % (dom["n"], dom.get("n_table"), len(good), path), flush=True)
    return 0 if not bad else EXIT_FAILED


# ---------------------------------------------------------------- merge
def _merge_paths(out):
    """(anchor table, summary) paths of `merge`: PREFIX -> PREFIX.anchors.tsv and
    PREFIX.summary.json; NAME.anchors.tsv -> NAME.summary.json; any other
    NAME.tsv -> NAME.summary.json (the real suffix is removed, never a fixed length)."""
    p = Path(out)
    if p.name.endswith(".anchors.tsv"):
        stem = p.name[:-len(".anchors.tsv")]
        tab = p
    elif p.suffix == ".tsv":
        stem, tab = p.stem, p
    else:
        stem, tab = p.name, p.with_name(p.name + ".anchors.tsv")
    if not stem:
        raise SystemExit("merge output name %s has no stem" % out)
    return str(tab), str(p.with_name(stem + ".summary.json"))


def _p_digits(path, ip):
    """Largest number of significant digits among the P entries of a table."""
    best = 0
    with open(path) as f:
        f.readline()
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) > ip:
                m = p[ip].lower().split("e")[0].replace("-", "").replace(".", "").lstrip("0")
                best = max(best, len(m))
                if best > 4:
                    break
    return best


# n_tests_source values that denote a genome-wide family fixed by the user
# (ms --n-tests, merge --n-tests, or a merge that inherited one); a later merge
# keeps such a family instead of recounting rows (0.7.3 / 0.7.4)
_FIXED_FAMILY_SOURCES = ("--n-tests", "shards (ms --n-tests)", "inputs (fixed family)")


# Cells that must round-trip exactly, in two groups. (i) Every cell a rule reads
# back: `dominance-merge` re-derives the stability and mode labels from LR.stable /
# k_direction / mode_label / mode_resolved, so k, its endpoints, k_boot_frac_abs_gt5
# and split_boot_agree are compared against rule edges. (ii) The non-additivity
# decision itself: `nonadditive` is `q_DOM1 < --dominance-fdr`, and `%.6g` printed
# q = 0.05000002 as `0.05` beside `nonadditive = 0`, a row that reads as a
# contradiction and that no reader can re-derive q from. pDOM1 is written exactly
# with q so the printed pair still reconstructs the call. Every other column keeps
# the short form: the merge only compares it numerically, within 1e-5 relative.
EXACT_CELLS = ("k", "k_lo", "k_hi", "k_boot_frac_abs_gt5", "split_boot_agree",
               "pDOM1", "q_DOM1")


def _fmt_cell(v, exact=True):
    """Cell text for a float.

    `exact=True` guarantees the text reads back as the same number: `%.6g` keeps
    the tables narrow, but it rounds, and a value that sits just past a rule edge
    (`k_boot_frac_abs_gt5` = 0.20000005 against `<= 0.2`, a k_lo/k_hi endpoint
    against MODE_EDGES, `split_boot_agree` against SPLIT_AGREE_MIN) then prints on
    the other side of that edge, and `dominance-merge` refuses the run's own shard.
    `repr` is the shortest text that round-trips, so fall back to it only when
    `%.6g` does not, and keep the short form everywhere it is faithful.
    """
    if not exact:
        return "%.6g" % v
    s = "%.6g" % v
    try:
        if float(s) == v:
            return s
    except ValueError:
        pass
    return repr(float(v))


def _jnum(v):
    """JSON-safe scalar at full precision (NaN/inf -> None, numpy -> python)."""
    if v is None:
        return None
    try:
        import numpy as _np
        if isinstance(v, (_np.integer,)):
            return int(v)
        if isinstance(v, (_np.floating, float)):
            v = float(v)
            return v if math.isfinite(v) else None
        if isinstance(v, (_np.bool_, bool)):
            return bool(v)
    except Exception:
        pass
    return v


_DM_MISSING = ("", "nan", "-nan", "inf", "-inf", "none", "null")


def _dm_num(v):
    """0.7.6: value of a dominance-table cell or sidecar entry as float, None if missing
    (the scan writes NaN/inf as 'nan'/'inf' in the table and as null in the JSON)."""
    if v is None:
        return None
    if isinstance(v, str):
        t = v.strip().lower()
        if t in _DM_MISSING:
            return None
        if t in ("true", "false"):
            return 1.0 if t == "true" else 0.0
        v = float(t)
    v = float(v)
    return v if math.isfinite(v) else None


def _dm_same(cell, raw, rel=1e-5):
    """True when a table cell (printed %.6g) and its sidecar value agree: both missing,
    or equal within the table's printed precision."""
    try:
        a_, b_ = _dm_num(cell), _dm_num(raw)
    except (TypeError, ValueError):
        return False
    if a_ is None or b_ is None:
        return a_ is None and b_ is None
    return abs(a_ - b_) <= rel * max(abs(b_), 1e-300)


def _dm_row_obj(rw, ci, LR):
    """Raw-key dict rebuilt from the row's printed cells (missing -> NaN)."""
    o = {}
    for k_ in LR.RAW_KEYS:
        x = _dm_num(rw[ci(k_)])
        o[k_] = (0 if x is None else int(x)) if k_ == "lrd_testable" else (float("nan") if x is None else x)
    return o


def cmd_dominance_merge(a):
    """0.7.4: combine `ms --dominance` runs over disjoint chromosome sets of ONE
    anchor table into one table whose q_DOM1 / non-additivity calls are BH over
    all loci of the anchor table (raw pDOM1 pooled at full precision from the
    runs' JSON sidecars). Refuses runs of different anchor tables, bootstrap,
    seed, merge gap or FDR level, overlapping chromosomes, edited run tables and
    an incomplete set of loci.

    0.7.5: each reproduced row is also checked against its sidecar's
    full-precision P and testability flag, because BH ranks the sidecar values
    while every other column comes from the table -- an edited sidecar used to
    yield a row whose P, q and non-additivity call contradict each other. Output
    paths that coincide with an input table or sidecar are refused (overwriting a
    shard destroyed the statistics the merge needs), and the FDR level read back
    from the runs must lie in (0, 1)."""
    from . import lrd as LR
    import numpy as _np
    runs = []
    for t in a.tables:
        jp = t[:-len(".dominance.tsv")] + ".dominance.json" if t.endswith(".dominance.tsv") else None
        if not jp or not os.path.exists(jp):
            raise SystemExit("dominance-merge: %s needs its .dominance.json next to it" % t)
        js = json.load(open(jp))
        if "raw_primary" not in js or "dominance_tsv_sha256" not in js:
            raise SystemExit("dominance-merge: %s was not written by hapdc >= 0.7.4; re-run `hapdc ms --dominance`" % jp)
        if _sha256_file(t) != js["dominance_tsv_sha256"]:
            raise SystemExit("dominance-merge: %s is not the table recorded in %s (SHA-256 differs)" % (t, jp))
        with open(t) as f:
            h = f.readline().rstrip("\n").split("\t")
            if h != list(LR.COLS):
                raise SystemExit("dominance-merge: header of %s is not the hapdc %s dominance header" % (t, _version()))
            rr = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
        runs.append(dict(t=t, jp=jp, js=js, rows=rr))
    keyf = ("anchors_table_sha256", "statistic", "merge_gap_bp", "bootstrap", "seed", "fdr", "n_loci_in_table",
            "split_agree_min", "minc_plug", "mode_rule")
    for k_ in keyf:
        vals = {json.dumps(r_["js"].get(k_), sort_keys=True) for r_ in runs}
        if len(vals) > 1:
            raise SystemExit("dominance-merge: the runs differ in %s (%s); only runs of one anchor table and one "
                             "set of LRD options can be combined" % (k_, ", ".join(sorted(vals))))
    if not runs[0]["js"].get("anchors_table_sha256"):
        raise SystemExit("dominance-merge: the runs do not record the anchor table's SHA-256")
    seen = {}
    for r_ in runs:
        for c_ in r_["js"].get("chromosomes_run") or []:
            if c_ in seen:
                raise SystemExit("dominance-merge: chromosome %s is in both %s and %s" % (c_, seen[c_], r_["t"]))
            seen[c_] = r_["t"]
    n_tab = int(runs[0]["js"]["n_loci_in_table"])
    n_all = sum(int(r_["js"]["n_loci"]) for r_ in runs)
    if n_all != n_tab:
        raise SystemExit("dominance-merge: the runs cover %d of the %d loci of the anchor table; a joint BH needs "
                         "all of them (missing chromosomes?)" % (n_all, n_tab))
    B = int(runs[0]["js"]["bootstrap"]); fdr = float(runs[0]["js"]["fdr"])
    for r_ in runs:
        _lvl = float(r_["js"]["fdr"])
        if not 0.0 < _lvl < 1.0:
            raise SystemExit("dominance-merge: %s records BH level %g; a level must lie in (0, 1)"
                             % (os.path.basename(r_["jp"]), _lvl))
    ci = LR.COLS.index
    good, bad = [], []
    for r_ in runs:
        raws = {(str(x["chrom"]), str(x["locus"]), str(x["lead_start"])): x for x in r_["js"]["raw_primary"]}
        for rw in r_["rows"]:
            key = (rw[ci("chrom")], rw[ci("locus")], rw[ci("lead_start")])
            rep = rw[ci("reproduced")] in ("True", "1", "true")
            if rep and key in raws:
                _x = raws.pop(key)
                # 0.7.6: every sidecar field that decides the call, stability and mode
                # (LR.RAW_KEYS) must match the row it is written into. 0.7.5 checked
                # only pDOM1 and lrd_testable, so an edited k_lo/k_hi/bootstrap field
                # gave a mode label contradicting the interval printed in the row; and
                # it compared a missing P as '' although the scan writes NaN as 'nan'
                # in the table and null in the JSON, refusing the software's own
                # untestable loci.
                _bad = [k_ for k_ in LR.RAW_KEYS if not _dm_same(rw[ci(k_)], _x.get(k_))]
                if _bad:
                    raise SystemExit("dominance-merge: %s locus %s:%s disagrees with %s in %s (%s); the calls "
                                     "would use one value while the row reports another"
                                     % (r_["t"], key[0], key[1], os.path.basename(r_["jp"]), ",".join(_bad),
                                        "; ".join("table %r JSON %r" % (rw[ci(k_)], _x.get(k_)) for k_ in _bad)))
                good.append((rw, _x))
            elif rep:
                raise SystemExit("dominance-merge: %s marks locus %s:%s reproduced but its JSON holds no raw P for "
                                 "it" % (r_["t"], key[0], key[1]))
            else:
                bad.append(rw)
        if raws:
            raise SystemExit("dominance-merge: %s lists %d reproduced loci in its JSON that are missing from the "
                             "table" % (r_["t"], len(raws)))
    good.sort(key=lambda g: (_chrom_key(g[0][ci("chrom")]), int(float(g[0][ci("lead_start")]))))
    def _o(x):
        return {k_: (_np.nan if (x.get(k_) is None and k_ != "lrd_testable") else x.get(k_)) for k_ in LR.RAW_KEYS}
    cc = LR.calls([_o(x) for _, x in good], B, fdr)
    # 0.7.6: the stability and mode labels must follow from the values the row prints.
    # Full-precision sidecar values can only differ from the printed ones within
    # %.6g, which matters only at a category edge; such a locus is refused rather
    # than labelled against its own interval.
    for (rw, _), c_ in zip(good, cc):
        if not c_["nonadditive"]:
            continue
        o_ = _dm_row_obj(rw, ci, LR)
        st_ = LR.stable(o_, B)
        lab = dict(k_stable=int(st_), k_direction=LR.k_direction(o_) if st_ else "",
                   mode_point_estimate=LR.mode_label(o_["k"]) if st_ else "k not stable",
                   mode_resolved=LR.mode_resolved(o_, st_))
        dif = [k_ for k_, v_ in lab.items() if v_ != c_[k_]]
        if dif:
            raise SystemExit("dominance-merge: locus %s:%s: %s from the sidecar (%s) differ from the values printed "
                             "in its row (%s); the row's k = %s, interval [%s, %s]"
                             % (rw[ci("chrom")], rw[ci("locus")], ",".join(dif),
                                ", ".join(str(c_[k_]) for k_ in dif), ", ".join(str(lab[k_]) for k_ in dif),
                                rw[ci("k")], rw[ci("k_lo")], rw[ci("k_hi")]))
    out_rows = []
    for (rw, _), c_ in zip(good, cc):
        rw = list(rw)
        for k_, v in dict(c_, bh_scope=LR.BH_SCOPE_ALL).items():
            rw[ci(k_)] = _fmt_cell(v, k_ in EXACT_CELLS) if isinstance(v, float) else ("" if v is None else str(v))
        out_rows.append(rw)
    out_rows += bad
    tab = a.out if a.out.endswith(".dominance.tsv") else a.out + ".dominance.tsv"
    # 0.7.5: writing over an input shard destroys the full-precision statistics the
    # merge needs and leaves that shard unusable as an input, so refuse it outright.
    _outs = {os.path.realpath(os.path.abspath(tab)),
             os.path.realpath(os.path.abspath(tab[:-len(".dominance.tsv")] + ".dominance.json"))}
    for r_ in runs:
        for f_ in (r_["t"], r_["jp"]):
            if os.path.realpath(os.path.abspath(f_)) in _outs:
                raise SystemExit("dominance-merge: output %s is one of the inputs; choose another --out"
                                 % os.path.basename(tab))
    d_ = os.path.dirname(os.path.abspath(tab)); os.makedirs(d_, exist_ok=True)
    with open(tab, "w") as f:
        f.write("\t".join(LR.COLS) + "\n")
        for rw in out_rows:
            f.write("\t".join(rw) + "\n")
    nadd = sum(c_["nonadditive"] for c_ in cc)
    modes = {}
    for c_ in cc:
        if c_["mode_resolved"]:
            modes[c_["mode_resolved"]] = modes.get(c_["mode_resolved"], 0) + 1
    js0 = runs[0]["js"]
    json.dump(dict(hapdc_version=_version(), command="dominance-merge", trait=js0.get("trait"),
                   anchors_table=js0.get("anchors_table"), anchors_table_sha256=js0["anchors_table_sha256"],
                   statistic=js0.get("statistic"), merge_gap_bp=js0.get("merge_gap_bp"), bootstrap=B,
                   seed=js0.get("seed"), fdr=fdr, n_loci_in_table=n_tab, n_loci=n_all, n_reproduced=len(good),
                   n_not_reproduced=len(bad), bh_scope=LR.BH_SCOPE_ALL, bh_n=(cc[0]["bh_n"] if cc else 0),
                   n_nonadditive=int(nadd), modes_resolved=modes, chromosomes_run=sorted(seen, key=_chrom_key),
                   dominance_tsv_sha256=_sha256_file(tab),
                   runs=[dict(table=os.path.realpath(os.path.abspath(r_["t"])),
                              sha256=r_["js"]["dominance_tsv_sha256"], chromosomes=r_["js"].get("chromosomes_run"),
                              n_loci=r_["js"]["n_loci"]) for r_ in runs]),
              open(tab[:-len(".dominance.tsv")] + ".dominance.json", "w"), indent=1)
    print("dominance-merge done: %d loci from %d runs, joint BH over %d testable loci, %d non-additive at BH %.2g -> %s"
          % (n_all, len(runs), cc[0]["bh_n"] if cc else 0, nadd, fdr, tab), flush=True)
    return 0 if not bad else EXIT_FAILED


def cmd_merge(a):
    """Combine per-chromosome `ms` anchor tables of one analysis; genome-wide Bonferroni.

    0.7.1: every table needs its summary.json (status completed, statistic M);
    the analysis fingerprints of all shards must be identical (same prep data,
    phenotype values, covariates and options; F6), anchors are identified by
    their prep marker indices (H18), --alpha must lie in (0, 1) and --n-tests,
    when given, must be at least the number of merged anchors (F2).

    0.7.5: the family-wise level is inherited like the family size. A merge over
    ms shards or over an earlier merge takes the level those inputs record, so a
    chained merge keeps the threshold it was given instead of resetting it to the
    CLI default (which loosened it and could flip an anchor to significant). An
    explicit --alpha overrides the inherited level and says so; inputs recording
    different levels are refused unless one is supplied."""
    if a.alpha is not None and not 0.0 < a.alpha < 1.0:
        raise SystemExit("--alpha must lie strictly between 0 and 1 (got %g)" % a.alpha)
    if a.n_tests is not None and a.n_tests < 1:
        raise SystemExit("--n-tests must be a positive integer (got %d)" % a.n_tests)
    from . import ms as M
    hdr, rows = None, []
    shards, sfiles, sroles, fps = [], [], [], []
    for p in a.tables:
        sj = _merge_paths(p)[1]          # same naming rule as merge output: a.anchors.tsv, a.tsv, a.b.tsv, a
        if not os.path.exists(sj):
            raise SystemExit("%s has no summary %s; merge needs the summary of every table" % (p, sj))
        m_ = json.load(open(sj))
        if m_.get("status") != "completed":
            raise SystemExit("%s records status %r (%s); not merged" % (sj, m_.get("status"), m_.get("reason")))
        if m_.get("statistic") != STATISTIC or "fingerprint" not in m_:
            raise SystemExit("%s was not written by hapdc >= 0.7.1 (statistic M with an analysis fingerprint); "
                             "re-run `hapdc ms` on this chromosome" % sj)
        _check_table_hash(p, m_, sj, "merge")
        with open(p) as f:
            h = f.readline().rstrip("\n").split("\t")
            if h != list(ANCHOR_COLS):
                raise SystemExit("header of %s is not the hapdc %s anchor-table header" % (p, _version()))
            rr = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
        hdr = h
        if len(rr) != int(m_.get("n_anchors", -1)):
            raise SystemExit("%s has %d anchors but its summary records %s" % (p, len(rr), m_.get("n_anchors")))
        rows += rr
        fps.append(m_["fingerprint"])
        shards.append(dict(table=os.path.realpath(os.path.abspath(p)), table_md5=_md5(p),
                           summary=os.path.realpath(os.path.abspath(sj)), trait=m_.get("trait"),
                           chromosomes=m_.get("chromosomes"), n_anchors=len(rr),
                            n_tests_bonf=m_.get("n_tests_bonf"), n_tests_source=m_.get("n_tests_source"),
                            alpha=m_.get("alpha"), is_merge=bool(m_.get("shards"))))
        sfiles.append(sj); sroles.append("shard_summary")
    for j, f_ in enumerate(fps[1:], 1):
        dif = _fp_diff(fps[0], f_)
        if dif:
            raise SystemExit("%s and %s come from different analyses (differ in: %s); only shards of one "
                             "analysis (same data, phenotype, covariates and options) can be merged"
                             % (a.tables[0], a.tables[j], ", ".join(dif)))
    ic = {h: j for j, h in enumerate(hdr)}
    key = [(int(r[ic["first_marker"]]), int(r[ic["last_marker"]])) for r in rows]
    if len(set(key)) < len(key):
        raise SystemExit("the same anchor appears in more than one table; pass each chromosome once")
    chroms_seen = list(dict.fromkeys(r[0] for r in rows))
    if a.expect_chroms:
        want = {_chrom_key(x.strip()) for x in a.expect_chroms.split(",") if x.strip()}
        got = {_chrom_key(c) for c in chroms_seen}
        if want != got:
            raise SystemExit("--expect-chroms: missing %s, unexpected %s"
                             % (sorted(want - got) or "none", sorted(got - want) or "none"))
    ip, isg, it = ic["P"], ic["sig_bonf"], ic["testable"]
    P = np.array([float(r[ip]) for r in rows])
    if not len(P):
        raise SystemExit("no anchors in the input tables")
    if not np.isfinite(P).all() or ((P <= 0) | (P > 1)).any():
        raise SystemExit("P in the input tables must be finite and lie in (0, 1]")
    # 0.7.3: a shard scanned with `ms --n-tests N` carries a genome-wide family
    # size; merge inherits it instead of silently shrinking the family to the
    # merged anchor count (which would loosen the threshold). Shards must agree,
    # and an explicit merge --n-tests must not contradict them.
    # 0.7.4: the same holds for an input that is itself a merge output whose
    # family was fixed (merge --n-tests, or inherited from ms --n-tests shards):
    # a second merge must not shrink it to the rows of the merged table. Any
    # input that records a family larger than its own rows is a fixed family.
    for s_ in shards:
        if (s_["n_tests_source"] in ("anchors scanned", "anchors merged") and s_["n_tests_bonf"] is not None
                and int(s_["n_tests_bonf"]) != int(s_["n_anchors"])):
            raise SystemExit("%s records n_tests_source %r but n_tests_bonf %s for %d anchors; the summary is "
                             "inconsistent (edited?)" % (s_["summary"], s_["n_tests_source"], s_["n_tests_bonf"],
                                                         s_["n_anchors"]))
    def _is_fixed(s_):
        return (s_["n_tests_source"] in _FIXED_FAMILY_SOURCES
                or (s_["n_tests_bonf"] is not None and int(s_["n_tests_bonf"]) > int(s_["n_anchors"])))
    fixed = [s_ for s_ in shards if _is_fixed(s_)]
    inherited = None
    if fixed:
        if len(fixed) != len(shards):
            raise SystemExit("some inputs carry a fixed genome-wide Bonferroni family (ms/merge --n-tests) and some "
                             "do not (%s); re-run the shards with one genome-wide --n-tests" % ", ".join(
                                 "%s:%s n=%s" % (os.path.basename(s_["table"]), s_["n_tests_source"], s_["n_tests_bonf"])
                                 for s_ in shards))
        vals = sorted({int(s_["n_tests_bonf"]) for s_ in fixed})
        if len(vals) > 1:
            raise SystemExit("inputs record different genome-wide --n-tests values %s; they belong to different "
                             "Bonferroni families" % vals)
        inherited = vals[0]
        if a.n_tests is not None and int(a.n_tests) != inherited:
            raise SystemExit("--n-tests %d contradicts the genome-wide count %d recorded by the inputs "
                             "(ms/merge --n-tests)" % (a.n_tests, inherited))
    if a.n_tests is not None:
        n_tests, nt_src = int(a.n_tests), "--n-tests"
    elif inherited is not None:
        n_tests = inherited
        nt_src = ("shards (ms --n-tests)" if all(s_["n_tests_source"] == "--n-tests" and
                                                   int(s_["n_tests_bonf"]) > 0 for s_ in shards)
                  and not any(s_.get("is_merge") for s_ in shards) else "inputs (fixed family)")
    else:
        n_tests, nt_src = len(rows), "anchors merged"
    # 0.7.5: the family-wise level defines the threshold as much as the family size
    # does, so a merge over ms or already-merged inputs inherits their alpha instead
    # of overwriting it with the CLI default (a second merge used to reset a 0.001
    # level to 0.05 and loosen the threshold 50-fold). An explicit --alpha must agree.
    alphas = sorted({float(s_["alpha"]) for s_ in shards if s_.get("alpha") is not None})
    inherited_alpha = alphas[0] if alphas else None
    if len(alphas) > 1 and a.alpha is None:
        raise SystemExit("inputs record different family-wise levels (%s); they cannot share one Bonferroni "
                         "threshold -- pass --alpha to merge them at one level" % alphas)
    if a.alpha is not None:
        alpha = float(a.alpha)
        if inherited_alpha is not None and abs(alpha - inherited_alpha) > 1e-12:
            print("note: --alpha %g overrides the family-wise level %g recorded by the inputs; the merged "
                  "table is written at %g" % (alpha, inherited_alpha, alpha), flush=True)
    else:
        alpha = inherited_alpha if inherited_alpha is not None else ALPHA
    if not 0.0 < alpha < 1.0:
        raise SystemExit("the family-wise level must lie strictly between 0 and 1 (got %g)" % alpha)
    if n_tests < len(rows):
        raise SystemExit("--n-tests %d is smaller than the %d merged anchors" % (n_tests, len(rows)))
    thr = alpha / n_tests
    for r, pv in zip(rows, P):
        r[isg] = str(int(pv < thr))
    out, sum_path = _merge_paths(a.out)
    src = {os.path.realpath(os.path.abspath(p)) for p in a.tables}
    src.update(os.path.realpath(os.path.abspath(p)) for p in sfiles)
    if {os.path.realpath(os.path.abspath(out)), os.path.realpath(os.path.abspath(sum_path))} & src:
        raise SystemExit("merge output would overwrite an input table or summary")
    testable = np.array([r[it] == "1" for r in rows])
    lam = float(core.lambda_gc(P[testable])) if testable.any() else float("nan")
    traits = sorted({str(s["trait"]) for s in shards})
    js = dict(trait=(traits[0] if len(traits) == 1 else traits), status="completed", statistic=STATISTIC,
              hapdc_version=_version(), tables=[s["table"] for s in shards], chromosomes=chroms_seen,
              n_anchors=len(rows), n_anchors_untestable=int((~testable).sum()), n_tests_bonf=n_tests,
              n_tests_source=nt_src,
              alpha=alpha, threshold_bonf=thr, n_sig=int((P < thr).sum()),
              lead_component_sig={c_: int(sum(1 for r_, pv in zip(rows, P) if pv < thr and r_[ic["lead_component"]] == c_))
                                  for c_ in ("SNP",) + M.COMPONENTS},
              lambda_gc=lam,
              fingerprint=fps[0], shards=shards,
              provenance=_provenance(a, list(a.tables) + sfiles, roles=["table"] * len(a.tables) + sroles))
    table_text = "\t".join(hdr) + "\n" + "".join("\t".join(r) + "\n" for r in rows)
    import hashlib
    js["anchors_sha256"] = hashlib.sha256(table_text.encode("utf-8")).hexdigest()
    summary_text = json.dumps(js, indent=1)
    # Complete both writes in the output directories before replacing either
    # destination. Invalid inputs leave existing results byte-for-byte intact.
    import tempfile
    staged = []
    for dest, content in ((out, table_text), (sum_path, summary_text)):
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         prefix=".hapdc-merge-", dir=os.path.dirname(os.path.abspath(dest)),
                                         delete=False) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
            staged.append(f.name)
    os.replace(staged[0], out)
    os.replace(staged[1], sum_path)
    print("merge done: %d anchors, threshold %.3g, %d significant, lambda_gc %.3f -> %s"
          % (len(rows), thr, js["n_sig"], lam, out))
    return 0


# ---------------------------------------------------------------- report
def cmd_report(a):
    """Manhattan and QQ SVGs of `ms`/`merge` anchor tables (statistic M). The
    Bonferroni line is the threshold recorded in each table's summary.json,
    not a count of the plotted p-values (0.7.1, F10)."""
    from . import lrd as LR
    out = _mkout(a.out)
    done = 0
    jobs = []
    for t in a.tables:
        sp = LR.summary_path(t)
        if not os.path.exists(sp):
            raise SystemExit("report: %s has no summary %s (report reads `hapdc ms` / `hapdc merge` output)" % (t, sp))
        sm = json.load(open(sp))
        if sm.get("status") != "completed" or sm.get("statistic") != STATISTIC:
            raise SystemExit("report: %s is not a completed hapdc >= 0.7.1 anchor table (status %r, statistic %r)"
                             % (t, sm.get("status"), sm.get("statistic")))
        # 0.7.4: the table must be the one its summary was written with
        # (SHA-256), and its rows must agree with the summary, so a figure
        # always traces to a verified result table
        _check_table_hash(t, sm, sp, "report")
        with open(t) as f:
            h = f.readline().rstrip("\n").split("\t")
            if h != list(ANCHOR_COLS):
                raise SystemExit("report: header of %s is not the hapdc %s anchor-table header" % (t, _version()))
            rr = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
        if len(rr) != int(sm.get("n_anchors", -1)):
            raise SystemExit("report: %s has %d anchors but its summary records %s" % (t, len(rr), sm.get("n_anchors")))
        ic = {k: j for j, k in enumerate(h)}
        p = np.array([float(r[ic["P"]]) for r in rr])
        thr = float(sm["threshold_bonf"])
        # P is written at %.17g (see the anchor writer), so the cell holds the same
        # double the flag was decided from: this comparison is exact, no tolerance.
        badsig = sum(1 for r, pv in zip(rr, p) if (pv < thr) != (r[ic["sig_bonf"]] == "1"))
        if badsig:
            raise SystemExit("report: %d row(s) of %s have sig_bonf inconsistent with P < %.6g (summary threshold)"
                             % (badsig, t, thr))
        st = np.array([int(r[ic["start_bp"]]) for r in rr])
        tb = np.array([r[ic["testable"]] == "1" for r in rr])
        tag = os.path.basename(t)[:-len(".anchors.tsv")] if t.endswith(".anchors.tsv") else os.path.basename(t)
        jobs.append(dict(table=t, summary=sp, tag=tag, p=p, st=st, tb=tb, chrom=[r[0] for r in rr], thr=thr,
                         sha256=sm.get("anchors_sha256"), trait=sm.get("trait"), n_sig=int((p < thr).sum())))
    # 0.7.4: figures are named after the table; two tables with the same name
    # would overwrite each other's figures, so that is refused before writing
    tags = [j_["tag"] for j_ in jobs]
    dup = sorted({x for x in tags if tags.count(x) > 1})
    if dup:
        raise SystemExit("report: tables %s share the name(s) %s and would overwrite each other's figures; "
                         "report them into separate --out directories or rename the tables"
                         % (", ".join(j_["table"] for j_ in jobs if j_["tag"] in dup), ", ".join(dup)))
    manifest = []
    for j_ in jobs:
        fm = os.path.join(out, "manhattan_%s.svg" % j_["tag"]); fq = os.path.join(out, "qq_%s.svg" % j_["tag"])
        report.write_manhattan_svg(fm, j_["p"], j_["st"], j_["chrom"], label="M", thr=j_["thr"])
        report.write_qq_svg(fq, j_["p"][j_["tb"]], label="M")
        manifest.append(dict(table=os.path.realpath(os.path.abspath(j_["table"])),
                             summary=os.path.realpath(os.path.abspath(j_["summary"])),
                             anchors_sha256=j_["sha256"], trait=j_["trait"], threshold_bonf=j_["thr"],
                             n_anchors=int(len(j_["p"])), n_sig=j_["n_sig"],
                             manhattan=os.path.basename(fm), manhattan_sha256=_sha256_file(fm),
                             qq=os.path.basename(fq), qq_sha256=_sha256_file(fq)))
        done += 1
    json.dump(dict(hapdc_version=_version(), figures=manifest), open(os.path.join(out, "report_manifest.json"), "w"),
              indent=1)
    print("report done: %d table(s) -> %s" % (done, out))
    return 0


# ---------------------------------------------------------------- selftest
def cmd_selftest(a):
    """End-to-end check of the `ms` path (anchor statistic M) and its invariances.

    Founder-haplotype blocks with known effects are scanned with the same
    functions `hapdc ms` calls (ld_blocks -> anchors -> ms_scan, statistic M).
    Checks: (1) an additive and (2) a diplotype-specific (compound genotype)
    signal are each detected at their causal anchor below the Bonferroni level;
    (3) over 200 null phenotypes the family-wise rate at that level is <= 0.10; (4) the combined p of a
    phenotype is identical scanned alone or in a batch with another phenotype;
    (5) recoding the alleles of every marker and (6) reordering the samples
    leave every anchor p-value unchanged. Exits non-zero on any failure.
    """
    from . import ms as M
    rng = np.random.default_rng(7)
    n, nblk, blk = 600, 12, 8
    m = nblk * blk
    H = np.zeros((2 * n, m), np.uint8)
    for b in range(nblk):
        F = rng.integers(0, 2, (4, blk)).astype(np.uint8)
        F[0] = 0
        H[:, b * blk:(b + 1) * blk] = F[rng.choice(4, 2 * n, p=[.4, .3, .2, .1])]
    meta = [("1", "m%d" % j, 1000 * (j + 1), "A", "C") for j in range(m)]
    pos = np.array([x[2] for x in meta])
    S, U = np.ones(n), np.eye(n)

    class _Batch(scan.Scan):
        """Several phenotype columns scanned together (variance ratio of column 0)."""
        def __init__(self, Hh, Y):
            super().__init__(Hh, meta, U, S, Y[:, 0])
            self._Y = (U.T @ Y) * self.w[:, None]

        def _design_matrix(self, rows, B):
            return self._Y

    def scan_all(Hh, Y):
        bl = core.ld_blocks(Hh, pos, dmin=0.8, max_span=200000, min_mk=2)["blocks"]
        anc = M.anchors([(int(s), int(e)) for s, e in bl], 16)
        sc = _Batch(Hh, Y)
        r = M.ms_scan(sc, anc, variants=("M",), nadd=True, nadds=False)
        return anc, r["P_MS"]["M"]

    c0 = slice(2 * blk, 3 * blk)                         # causal block 2
    def hap_of(Hh, sl):
        F0 = (Hh[:, sl] == 0).all(1)
        return F0[0::2].astype(float), F0[1::2].astype(float)
    h1, h2 = hap_of(H, c0)
    fails = []
    tests = {"additive": h1 + h2, "diplotype": h1 * h2 * 1.0}
    for tag, g in tests.items():
        y = (0.45 if tag == "additive" else 1.2) * g + rng.normal(0, 1.0, n)
        y = (y - y.mean()) / y.std()
        anc, P = scan_all(H, y[:, None])
        thr = 0.05 / len(anc)
        hit = [k for k, (s, e, _) in enumerate(anc) if s <= c0.start and e >= c0.stop]
        lead = int(np.argmin(P[:, 0]))
        ok = bool(P[lead, 0] < thr and lead in hit)
        print("%-10s lead anchor %d (causal %s) p=%.3g  threshold %.3g  %s"
              % (tag, lead, hit, P[lead, 0], thr, "PASS" if ok else "FAIL"))
        if not ok:
            fails.append(tag)
    # (3) 200 null phenotypes scanned as one batch: family-wise rate at the
    # Bonferroni level (expected <= 0.05; fail above 0.10, i.e. > 3 binomial SE)
    Y0 = rng.normal(0, 1.0, (n, 200))
    anc, PN = scan_all(H, Y0)
    fw = float((PN.min(0) < 0.05 / len(anc)).mean())
    ok = fw <= 0.10
    print("null       family-wise rate %.3f over 200 null phenotypes (Bonferroni 0.05)  %s"
          % (fw, "PASS" if ok else "FAIL"))
    if not ok:
        fails.append("null")
    y0 = Y0[:, 0]
    P0 = PN[:, :1]
    # (4) batch invariance: same phenotype alone and next to a pure-noise column
    yb = np.column_stack([y0, rng.normal(0, 1.0, n) * 1e-3 + (H[0::2, 0] == H[1::2, 0])])
    _, Pb = scan_all(H, yb)
    d = float(np.max(np.abs(np.log(Pb[:, 0]) - np.log(P0[:, 0]))))
    ok = d < 1e-9
    print("batched    max |log p - log p0| = %.2e  %s" % (d, "PASS" if ok else "FAIL"))
    if not ok:
        fails.append("batch")
    # (5) allele recoding of every marker, (6) sample reordering
    perm = rng.permutation(n)
    Hf = (1 - H).astype(np.uint8)
    _, Pf = scan_all(Hf, y0[:, None])
    Hp = np.ascontiguousarray(H.reshape(n, 2, m)[perm].reshape(2 * n, m))
    _, Pp = scan_all(Hp, y0[perm][:, None])
    for tag, Q in (("recoded", Pf), ("reordered", Pp)):
        d = float(np.max(np.abs(np.log(Q[:, 0]) - np.log(P0[:, 0]))))
        ok = d < 1e-6
        print("%-10s max |log p - log p0| = %.2e  %s" % (tag, d, "PASS" if ok else "FAIL"))
        if not ok:
            fails.append(tag)
    print("selftest:", "all checks passed" if not fails else "FAILED: " + ", ".join(fails))
    return 0 if not fails else 1

def main(argv=None):
    p = argparse.ArgumentParser(prog="hapdc", description="Multi-scale haplotype and diplotype association scans in a linear mixed model")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("prep", help="intersect VCF, GRM and phenotypes")
    q.add_argument("vcf"); q.add_argument("grm", help="GCTA .grm prefix, or 'auto' to compute a VanRaden GRM from the VCF"); q.add_argument("pheno", help="comma separated phenotype tables (header; IID then one column per trait)")
    q.add_argument("--grm-thin", type=int, default=10, help="with grm=auto: use every k-th marker")
    q.add_argument("out"); q.add_argument("--nmax", type=int, default=None)
    q.add_argument("--miss", default="-9", help="comma separated missing codes")
    q.add_argument("--skip-unphased", action="store_true",
                   help="drop markers that carry an unphased heterozygote (0/1) instead of stopping; "
                        "the number dropped is printed and recorded in meta.json")
    q.set_defaults(func=cmd_prep)

    q = sub.add_parser("ms", help="multi-scale anchor scan (anchor statistic M, Bonferroni over anchors)")
    q.add_argument("data", help="directory written by `hapdc prep`"); q.add_argument("out")
    q.add_argument("trait", type=int, help="0-based trait column from prep")
    q.add_argument("--covar", default=None, help="tab-separated covariate table: IID then numeric columns, header line; the intercept is always added, do not include it")
    q.add_argument("--covar-rank", choices=["drop", "error"], default="drop",
                   help="covariate columns that are constant or linearly dependent on the intercept and earlier columns (checked on the analysed samples, before REML): drop and log them (default) or stop with an error")
    q.add_argument("--lambda-ref", default=None,
                   help="optional LO,HI condition-matched null range of lambda_gc (from null phenotypes scanned with the same panel and options); only reported, never used to change the threshold")
    q.add_argument("--transform", choices=["int", "none"], default="int",
                   help="phenotype transformation: rank-based inverse normal (default; skipped for binary traits) or none")
    q.add_argument("--chrom", default=None, help="comma separated subset of chromosomes")
    q.add_argument("--n-tests", type=int, default=None,
                   help="genome-wide anchor count for the Bonferroni threshold when --chrom scans a subset "
                        "(must be >= the anchors scanned in this run)")
    q.add_argument("--anchor-min", type=int, default=16, help="minimum markers per anchor")
    q.add_argument("--ld-dmin", type=float, default=0.8); q.add_argument("--ld-maxspan", type=int, default=200000)
    q.add_argument("--ld-hapcover", type=float, default=0.8, help="split an LD block until haplotypes with frequency >= --minf cover this fraction of chromosomes")
    q.add_argument("--minf", type=float, default=0.05, help="haplotype frequency floor, used both for LD-block splitting and for haplotype classes")
    q.add_argument("--minc", type=int, default=5)
    q.add_argument("--chunk", type=int, default=500, help="anchors per batch (memory)")
    q.add_argument("--jobs", type=int, default=1, help="chromosomes scanned in parallel (POSIX fork); results identical to --jobs 1")
    q.add_argument("--anchor-jobs", type=int, default=1,
                   help="opt-in Linux fork workers for anchor batches within a chromosome (discovery ms only); "
                        "use --jobs 1 --threads 1 and enough --chunk batches to occupy the workers")
    q.add_argument("--threads", type=int, default=0, help="BLAS threads per worker (default 1; more threads give no speed-up for hapdc's small per-unit matrices)")
    q.add_argument("--trait-name", default=None)
    q.add_argument("--kernel-power", choices=["auto", "1"], default="1",
                   help="relationship kernel: 1 = standard GRM (default); auto = spectral power K^g selected by REML (LRT, 1 df, 0.05), sensitivity analysis")
    q.add_argument("--variants", default="M", help=argparse.SUPPRESS)
    q.add_argument("--kernel", choices=["prep", "A", "AD"], default="prep",
                   help="null-model kernel: prep = GRM written by `prep` (default); A = additive kernel from the phased haplotypes; "
                        "AD = additive + dominance (Vitezica 2013), dominance share by REML")
    q.add_argument("--loco", action="store_true", help="leave-one-chromosome-out kernel (with --kernel A or AD)")
    q.add_argument("--kernel-thin", type=int, default=1, help="use every k-th marker for --kernel A/AD")
    q.add_argument("--kernel-maf", type=float, default=0.01, help="minor allele frequency floor for --kernel A/AD markers")
    g = q.add_argument_group("mode of inheritance of detected loci (LRD; adds no detections)")
    g.add_argument("--dominance", metavar="ANCHORS_TSV", default=None,
                   help="anchor table of a finished `ms`/`merge` run with the SAME data and options; its significant "
                        "anchors (statistic --dominance-stat) are merged into loci and, at each lead anchor, the LRD "
                        "non-additivity test (DOM1, 1 df), theta and the dominance ratio k = d/a with a bootstrap CI "
                        "are written to OUT/<trait>.dominance.tsv. The lead p-values are recomputed and checked.")
    g.add_argument("--dominance-stat", default="M", help=argparse.SUPPRESS)
    g.add_argument("--dominance-gap", type=int, default=1000000, help="merge significant anchors closer than this many bp (default 1e6)")
    g.add_argument("--dominance-boot", type=int, default=500, help="bootstrap replicates for the CI of k (default 500; 0 = none)")
    g.add_argument("--dominance-fdr", type=float, default=0.05, help="Benjamini-Hochberg level of the non-additivity call (default 0.05)")
    g.add_argument("--seed", type=int, default=20261128, help="seed of the dominance bootstrap (default 20261128)")
    q.set_defaults(func=cmd_ms)

    q = sub.add_parser("merge", help="combine per-chromosome `ms` anchor tables with a genome-wide Bonferroni threshold")
    q.add_argument("out", help="output prefix"); q.add_argument("tables", nargs="+")
    q.add_argument("--alpha", type=float, default=None,
                   help="family-wise level, strictly between 0 and 1. Default: the level the inputs record "
                        "(ms summaries and earlier merges carry it, 0.7.5), else 0.05")
    q.add_argument("--n-tests", type=int, default=None,
                   help="size of the Bonferroni family when the merged tables are themselves a subset of the genome "
                        "(must be >= the number of merged anchors). Default: the family recorded by the inputs when "
                        "they carry a fixed one (ms --n-tests shards, or a previous merge with a fixed family; 0.7.3/"
                        "0.7.4), otherwise the merged anchor count")
    q.add_argument("--expect-chroms", default=None,
                   help="comma separated chromosomes that must all be present (and nothing else); guards against a missing shard")
    q.set_defaults(func=cmd_merge)

    q = sub.add_parser("dominance-merge", help="combine per-chromosome `ms --dominance` runs of one anchor table; "
                                               "BH over all loci (0.7.4)")
    q.add_argument("out", help="output prefix (writes OUT.dominance.tsv and OUT.dominance.json)")
    q.add_argument("tables", nargs="+", help="OUT/<trait>.dominance.tsv files of the runs (JSON next to each)")
    q.set_defaults(func=cmd_dominance_merge)

    q = sub.add_parser("report", help="SVG Manhattan and QQ figures of `ms` / `merge` anchor tables")
    q.add_argument("tables", nargs="+", help="anchor tables (NAME.anchors.tsv with NAME.summary.json next to it)")
    q.add_argument("--out", default="report")
    q.set_defaults(func=cmd_report)

    q = sub.add_parser("selftest", help="known-architecture sanity check")
    q.set_defaults(func=cmd_selftest)

    a = p.parse_args(argv)
    # BLAS threading: the per-unit matrices are small, so multithreaded BLAS adds
    # spin-wait overhead without speed-up (and oversubscribes Slurm allocations,
    # where os.cpu_count() reports the whole node). Default 1 thread; --threads overrides.
    global _BLAS_LIMIT
    _BLAS_LIMIT = _limit_blas(int(getattr(a, "threads", 0) or 1))
    try:
        return a.func(a)
    except io.InputError as e:
        print("error: %s" % e, file=sys.stderr, flush=True)
        return 1
    except core.AnalysisFailed as e:
        print("FAILED: %s" % e, file=sys.stderr, flush=True)
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
