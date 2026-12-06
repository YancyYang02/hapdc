"""hapdc 0.7.5: a merge inherits the family-wise level instead of resetting it;
dominance-merge refuses a sidecar that disagrees with its table and an output that
overwrites an input; the LRD level must be a level; and the marker cap stops the
VCF reader before the next record instead of truncating after it."""
import csv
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


# ------------------------------------------------- 1 chained merge keeps alpha
def test_second_merge_keeps_the_alpha(tmp_path):
    A = F.analysis()
    tabs = [A["ms"]["1"] / "y.anchors.tsv", A["ms"]["2"] / "y.anchors.tsv"]
    N = 5000
    m1 = tmp_path / "m1"
    assert run(["merge", m1, *tabs, "--n-tests", N, "--alpha", 0.001]) == 0
    s1 = summ(m1)
    assert s1["alpha"] == 0.001 and abs(s1["threshold_bonf"] - 0.001 / N) < 1e-18
    n1 = s1["n_sig"]
    # second merge without --alpha: same level, same threshold, same calls
    m2 = tmp_path / "m2"
    assert run(["merge", m2, str(m1) + ".anchors.tsv"]) == 0
    s2 = summ(m2)
    assert s2["alpha"] == 0.001 and abs(s2["threshold_bonf"] - 0.001 / N) < 1e-18
    assert s2["n_sig"] == n1 == int(s2["n_sig"])
    R1, R2 = rows(m1), rows(m2)
    assert [r["sig_bonf"] for r in R1] == [r["sig_bonf"] for r in R2]
    # the level the default would have imposed is genuinely looser, so a reset would show
    assert abs(0.05 / N - s2["threshold_bonf"]) > 0
    # an explicit level still wins and is carried onward
    m3 = tmp_path / "m3"
    assert run(["merge", m3, str(m2) + ".anchors.tsv", "--alpha", 0.02]) == 0
    assert summ(m3)["alpha"] == 0.02
    m4 = tmp_path / "m4"
    assert run(["merge", m4, str(m3) + ".anchors.tsv"]) == 0
    assert summ(m4)["alpha"] == 0.02 and abs(summ(m4)["threshold_bonf"] - 0.02 / N) < 1e-18


def test_merge_refuses_inputs_of_different_levels(tmp_path):
    A = F.analysis()
    tabs = []
    for ch in ("1", "2"):
        d = tmp_path / ("sh" + ch); d.mkdir()
        F.copy_shard(A["ms"][ch], d)
        sj = d / "y.summary.json"; s = json.loads(sj.read_text())
        s["alpha"] = 0.01 if ch == "2" else 0.05
        sj.write_text(json.dumps(s, indent=1))
        tabs.append(str(d / "y.anchors.tsv"))
    with pytest.raises(SystemExit, match="different family-wise levels"):
        run(["merge", tmp_path / "m", *tabs])
    # an explicit level merges them
    assert run(["merge", tmp_path / "m2", *tabs, "--alpha", 0.05]) == 0
    assert summ(tmp_path / "m2")["alpha"] == 0.05
    with pytest.raises(SystemExit, match="strictly between"):
        run(["merge", tmp_path / "m3", *tabs, "--alpha", 1.5])


# ------------------------------------------------------- 2 LRD dominance layer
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


def test_dominance_merge_refuses_edited_sidecar(tmp_path):
    tab = _loose_table(tmp_path)
    _, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"])
    _, c2 = _dom(tmp_path, tab, "c2", ["--chrom", "2"])
    jp = c2.with_name("y.dominance.json")
    js = json.loads(jp.read_text())
    hit = [x for x in js["raw_primary"] if x.get("pDOM1") is not None]
    assert hit, "fixture has no tested locus to edit"
    hit[0]["pDOM1"] = 1e-9
    jp.write_text(json.dumps(js, indent=1))
    before = c2.read_bytes()
    with pytest.raises(SystemExit, match="disagrees"):
        run(["dominance-merge", tmp_path / "mg" / "y", c1, c2])
    assert c2.read_bytes() == before
    assert not (tmp_path / "mg" / "y.dominance.tsv").exists()


def test_dominance_merge_refuses_overwriting_an_input(tmp_path):
    tab = _loose_table(tmp_path)
    _, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"])
    _, c2 = _dom(tmp_path, tab, "c2", ["--chrom", "2"])
    before = c1.read_bytes()
    with pytest.raises(SystemExit, match="one of the inputs"):
        run(["dominance-merge", str(c1)[:-len(".dominance.tsv")], c1, c2])
    assert c1.read_bytes() == before
    # and the shard is still usable afterwards
    assert run(["dominance-merge", tmp_path / "mg" / "y", c1, c2]) == 0


@pytest.mark.parametrize("lvl", ["2", "-0.1", "0", "1"])
def test_dominance_fdr_must_be_a_level(tmp_path, lvl):
    tab = _loose_table(tmp_path)
    with pytest.raises(SystemExit, match="strictly between 0 and 1"):
        _dom(tmp_path, tab, "bad" + lvl.replace("-", "m").replace(".", "p"), ["--dominance-fdr", lvl])
    assert not (tmp_path / ("bad" + lvl.replace("-", "m").replace(".", "p")) / "y.dominance.tsv").exists()


# ------------------------------------------------------------- 3 marker cap
def _vcf(path, recs):
    path.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\tc\n"
                    + "".join("1\t%d\tm%d\tA\tC\t.\tPASS\t.\tGT:PS\t%s\n" % (100 * (i + 1), i, "\t".join(g))
                              for i, g in enumerate(recs)))
    return path


def test_marker_cap_stops_before_the_next_record(tmp_path):
    good = [["0|1:200", "1|1:.", "0|0:."], ["1|0:200", "0|1:200", "0|0:."], ["0|1:200", "0|0:.", "1|1:."]]
    # a fourth marker whose sample a carries a second phase set: kept => refused
    after = [["0|1:300", "1|0:200", "0|0:."]]
    v = _vcf(tmp_path / "cap.vcf", good + after)
    ids, H, meta, dropped = io.read_vcf(str(v), nmax=3)
    assert H.shape[1] == 3 and len(meta) == 3
    with pytest.raises(io.InputError, match="more than one phase set"):
        io.read_vcf(str(v), nmax=4)
    # the cap is a record boundary, not a truncation after reading
    ids2, H2, meta2, _ = io.read_vcf(str(v), nmax=2)
    assert H2.shape[1] == 2 and [m[0] for m in meta2] == [m[0] for m in meta[:2]]
    for bad in (0, -3):
        with pytest.raises(io.InputError, match="positive marker count"):
            io.read_vcf(str(v), nmax=bad)


def test_dominance_merge_rejects_an_impossible_recorded_level(tmp_path):
    tab = _loose_table(tmp_path)
    _, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"])
    _, c2 = _dom(tmp_path, tab, "c2", ["--chrom", "2"])
    # both runs must record the same impossible level, or the "runs differ" guard
    # fires first and the range check is never reached
    for c in (c1, c2):
        jp = c.with_name("y.dominance.json")
        js = json.loads(jp.read_text()); js["fdr"] = 2
        jp.write_text(json.dumps(js, indent=1))
    with pytest.raises(SystemExit, match="must lie in"):
        run(["dominance-merge", tmp_path / "mg" / "y", c1, c2])
    assert not (tmp_path / "mg" / "y.dominance.tsv").exists()
