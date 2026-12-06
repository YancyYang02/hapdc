"""Small genuine hapdc 0.7.1 analyses for tests (prep + per-chromosome ms)."""
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

_CACHE = {}
MS_OPTS = ["--anchor-min", "6"]


def write_vcf(path, h, chroms, ids):
    with open(path, "w") as f:
        f.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ids) + "\n")
        n = len(ids)
        for j in range(h.shape[1]):
            f.write("%s\t%d\tm%d\tA\tC\t.\tPASS\t.\tGT\t" % (chroms[j], 1000 * (j + 1), j)
                    + "\t".join("%d|%d" % (h[2 * i, j], h[2 * i + 1, j]) for i in range(n)) + "\n")


def make_data(root, n=150, m_per=30, seed=11, effect=1.5, seg=5):
    """Two chromosomes with block structure; trait y has a haplotype effect on
    chromosome 1 and trait z is pure noise. Returns (vcf, pheno, covar)."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    founders = rng.binomial(1, 0.45, (8, 2 * m_per))
    h = np.empty((2 * n, 2 * m_per), int)
    for s0 in range(0, 2 * m_per, seg):
        # independent founder choice per segment: LD blocks of about `seg` markers
        h[:, s0:s0 + seg] = founders[rng.integers(0, 8, 2 * n)][:, s0:s0 + seg]
    flip = rng.random(h.shape) < 0.03
    h = np.where(flip, 1 - h, h).astype(int)
    chroms = ["1"] * m_per + ["2"] * m_per
    ids = ["s%d" % i for i in range(n)]
    write_vcf(root / "g.vcf", h, chroms, ids)
    hap_cls = (h[:, 8] * 4 + h[:, 9] * 2 + h[:, 10])
    eff = np.where(hap_cls == 5, effect, 0.0)
    g = eff[0::2] + eff[1::2]
    y = g + rng.normal(size=n)
    z = rng.normal(size=n)
    c = rng.normal(size=n)
    (root / "ph.tsv").write_text("FID\tIID\ty\tz\n" + "".join("%s\t%s\t%.6f\t%.6f\n" % (i, i, a, b)
                                                         for i, a, b in zip(ids, y, z)))
    (root / "cv.tsv").write_text("FID\tIID\tc\n" + "".join("%s\t%s\t%.6f\n" % (i, i, v) for i, v in zip(ids, c)))
    return root / "g.vcf", root / "ph.tsv", root / "cv.tsv"


def analysis(key="base"):
    """Cached: prep directory and per-chromosome + whole-genome ms outputs of trait y.
    Callers must copy files before modifying them."""
    if key in _CACHE:
        return _CACHE[key]
    from hapdc import cli
    root = Path(tempfile.mkdtemp(prefix="hapdc071_"))
    vcf, ph, cv = make_data(root)
    prep = root / "prep"
    assert cli.main(["prep", str(vcf), "auto", str(ph), str(prep), "--grm-thin", "1"]) == 0
    out = {}
    for ch in ("1", "2"):
        d = root / ("ms_chr" + ch)
        assert cli.main(["ms", str(prep), str(d), "0", "--chrom", ch, "--jobs", "1"] + MS_OPTS) == 0
        out[ch] = d
    d = root / "ms_all"
    assert cli.main(["ms", str(prep), str(d), "0", "--jobs", "1"] + MS_OPTS) == 0
    out["all"] = d
    cli._MS_CTX.clear()
    res = dict(root=root, prep=prep, ph=ph, cv=cv, vcf=vcf, ms=out)
    _CACHE[key] = res
    return res


def copy_shard(src_dir, dst_dir, name="y"):
    dst_dir = Path(dst_dir); dst_dir.mkdir(parents=True, exist_ok=True)
    for suf in (".anchors.tsv", ".summary.json"):
        shutil.copyfile(Path(src_dir) / (name + suf), dst_dir / (name + suf))
    return dst_dir / (name + ".anchors.tsv"), dst_dir / (name + ".summary.json")
