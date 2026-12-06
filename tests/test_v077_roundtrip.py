"""hapdc 0.7.7: the dominance table a run writes must read back as the run's own
values, so `dominance-merge` accepts every shard the scan produces.

0.7.6 re-derives the stability and mode labels from a row's *printed* cells and
refuses a locus whose labels disagree. The cells print `%.6g`, so a value that
sits just past a rule edge (`k_boot_frac_abs_gt5` = 0.20000005 against `<= 0.2`,
`split_boot_agree` against SPLIT_AGREE_MIN, k_lo/k_hi against the MODE_EDGES
boundaries) is printed on the other side of that edge and the run is refused by
its own merge.
"""
import csv
import json

import pytest

import fixture071 as F
from hapdc import cli, lrd as LR


def run(argv):
    try:
        return cli.main([str(x) for x in argv])
    finally:
        cli._MS_CTX.clear()


def _loose_table(tmp_path):
    A = F.analysis()
    t, sj = F.copy_shard(A["ms"]["all"], tmp_path / "loose")
    s = json.loads(sj.read_text())
    R = list(csv.DictReader(open(t), delimiter="\t"))
    thr = min(sorted(float(r["P"]) for r in R)[-1] * 1.0001, 0.999)
    L = t.read_text().splitlines()
    h = L[0].split("\t")
    ip, isg = h.index("P"), h.index("sig_bonf")
    out = [L[0]]
    for ln in L[1:]:
        f = ln.split("\t")
        f[isg] = str(int(float(f[ip]) < thr))
        out.append("\t".join(f))
    t.write_text("\n".join(out) + "\n")
    import hashlib
    s.update(threshold_bonf=thr, anchors_sha256=hashlib.sha256(t.read_bytes()).hexdigest())
    sj.write_text(json.dumps(s, indent=1))
    return t


def _edge(monkeypatch, field, value):
    """Give the first bootstrapped unit a set of bootstrap results that puts one
    field exactly across its rule edge, and nothing else out of the ordinary."""
    orig = LR.Unit.boot
    seen = {"n": 0}

    def boot(self, *a, **k):
        res = orig(self, *a, **k)
        seen["n"] += 1
        if seen["n"] == 1:
            res.update(k_boot_ok=int(res["boot_B"]), k_lo=-0.1, k_hi=0.1, k_boot_med=0.0,
                       k_boot_frac_abs_gt5=0.0, split_boot_agree=0.95)
            res[field] = value
        return res

    monkeypatch.setattr(LR.Unit, "boot", boot)


def _dom(tmp_path, tab, name, extra=()):
    A = F.analysis()
    d = tmp_path / name
    # --dominance-fdr 0.9 so every testable locus is called non-additive: the
    # stability and mode labels (the ones re-derived from the printed row) are
    # only written for called loci.
    rc = run(["ms", A["prep"], d, 0, "--dominance", tab, "--dominance-boot", 20,
              "--dominance-gap", 0, "--dominance-fdr", 0.9, *extra] + F.MS_OPTS)
    return rc, d / "y.dominance.tsv"


def _shards(tmp_path, **edge):
    tab = _loose_table(tmp_path)
    if edge:
        field, value = next(iter(edge.items()))
        _edge_ctx = pytest.MonkeyPatch()
        try:
            _edge(_edge_ctx, field, value)
            _, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"])
            _edge(_edge_ctx, field, value)
            _, c2 = _dom(tmp_path, tab, "c2", ["--chrom", "2"])
        finally:
            _edge_ctx.undo()
    else:
        _, c1 = _dom(tmp_path, tab, "c1", ["--chrom", "1"])
        _, c2 = _dom(tmp_path, tab, "c2", ["--chrom", "2"])
    return c1, c2


# ------------------------------------------------- the formatter itself
@pytest.mark.parametrize("v", [0.20000005, 0.2, -0.50000004, 0.50000004, 1.2499999, 0.9499999999,
                               1.0 / 3, 2.0 ** -30, 1e-300, 1.0 + 1e-12])
def test_cell_text_reads_back_as_the_same_float(v):
    assert float(cli._fmt_cell(v)) == v


def test_cell_text_stays_short_when_the_short_form_is_exact():
    assert cli._fmt_cell(0.2) == "0.2"
    assert cli._fmt_cell(0.5) == "0.5"
    assert cli._fmt_cell(1.0) == "1"


def test_cell_text_round_trips_over_random_values():
    """No float, whatever its magnitude, may come back as a different number."""
    import random
    import struct
    rng = random.Random(20261204)
    vals = []
    for _ in range(4000):
        u = rng.random()
        if u < 0.3:
            e = rng.choice([0.0, 0.2, 0.5, -0.5, 0.9, 1.25, -1.25]) + rng.choice([-1, 1]) * 10 ** rng.randint(-9, -6)
            vals.append(e)
        elif u < 0.6:
            vals.append(rng.uniform(-1e3, 1e3))
        elif u < 0.8:
            vals.append(struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0])
        else:
            vals.append(rng.choice([0.0, -0.0, 1.0, -1.0, 1e-320, 1e308]))
    bad = [v for v in vals
           if not (v != v or float(cli._fmt_cell(v)) == v)]
    assert not bad, bad[:5]


def test_every_field_the_label_rules_read_is_written_exactly():
    """EXACT_CELLS must cover whatever stable / k_direction / mode_resolved /
    mode_label read, or a future rule could be re-derived from a rounded cell."""
    import inspect
    import re
    read = set()
    for fn in (LR.stable, LR.k_direction, LR.mode_resolved, LR.mode_label):
        src = inspect.getsource(fn)
        read |= set(re.findall(r"""o\w*\[["'](\w+)["']\]""", src))
        read |= set(re.findall(r"""o\w*\.get\(["'](\w+)["']""", src))
    # int-typed fields round-trip through %.6g unchanged, so they need no entry
    ints = {"boot_B", "k_boot_ok"}
    assert read - ints <= set(cli.EXACT_CELLS), sorted(read - ints - set(cli.EXACT_CELLS))


def test_short_form_is_kept_for_ordinary_table_values():
    """The round-trip fallback must not widen cells that were already exact."""
    import random
    rng = random.Random(7)
    wide = [v for v in (round(rng.uniform(0, 9), k) for k in [3] for _ in range(500))
            if cli._fmt_cell(v) != "%.6g" % v]
    assert not wide, wide[:5]


# ---------------------------------------------------- end to end, real scan
@pytest.mark.parametrize("field,value", [("k_boot_frac_abs_gt5", 0.20000005),
                                        ("split_boot_agree", float(LR.SPLIT_AGREE_MIN) - 5e-8)])
def test_merge_accepts_a_shard_written_at_a_rule_edge(tmp_path, field, value):
    c1, c2 = _shards(tmp_path, **{field: value})
    rows = list(csv.DictReader(open(c2 if c2.exists() else c1), delimiter="\t"))
    row = [r for r in rows if r[field]][0]
    assert row[field], "fixture did not write %s" % field
    # the cell must read back as the run's own value ...
    assert float(row[field]) == value
    # ... and the value must be one the short form would have moved across a rule
    num = ("k", "k_lo", "k_hi", "k_boot_ok", "boot_B", "k_boot_frac_abs_gt5", "split_boot_agree")
    full = {c: float(row[c]) for c in num if row.get(c)}
    short = dict(full); short[field] = float("%.6g" % value)
    B = int(row["boot_B"])
    flip = (LR.stable(full, B) != LR.stable(short, B)
            or LR.mode_resolved(full, True) != LR.mode_resolved(short, True))
    assert flip, "the chosen value does not straddle a rule edge"
    out = tmp_path / "mg" / "y"
    assert run(["dominance-merge", out, c1, c2]) == 0
    M = list(csv.DictReader(open(out.with_name("y.dominance.tsv")), delimiter="\t"))
    assert len(M) == 7


def test_merge_still_refuses_a_sidecar_edited_off_its_row(tmp_path):
    c1, c2 = _shards(tmp_path)
    jp = c2.with_name("y.dominance.json")
    js = json.loads(jp.read_text())
    hit = [x for x in js["raw_primary"] if x.get("k_boot_frac_abs_gt5") is not None]
    hit[0]["k_boot_frac_abs_gt5"] = float(hit[0]["k_boot_frac_abs_gt5"]) + 0.75
    jp.write_text(json.dumps(js, indent=1))
    with pytest.raises(SystemExit, match="disagrees"):
        run(["dominance-merge", tmp_path / "mg" / "y", c1, c2])


# ---------------------------------------------- P is written at full precision
def test_anchor_p_cell_carries_the_whole_double(tmp_path):
    """`report` compares the P cell it reads against the summary threshold, so that
    cell has to be the same double `sig_bonf` was decided from: the anchor writer
    emits `%.17g`, and a short form here would make the check decide on rounding."""
    A = F.analysis()
    t, _ = F.copy_shard(A["ms"]["all"], tmp_path / "pp")
    L = t.read_text().splitlines()
    ip = L[0].split("\t").index("P")
    cells = [ln.split("\t")[ip] for ln in L[1:]]
    assert cells
    bad = [c for c in cells if "%.17g" % float(c) != c]
    assert not bad, bad[:3]


def test_report_still_refuses_a_flag_that_contradicts_its_p(tmp_path):
    A = F.analysis()
    t, sj = F.copy_shard(A["ms"]["all"], tmp_path / "rp2")
    s = json.loads(sj.read_text())
    import hashlib
    L = t.read_text().splitlines()
    isg = L[0].split("\t").index("sig_bonf")
    f = L[1].split("\t")
    f[isg] = "1" if f[isg] == "0" else "0"
    L[1] = "\t".join(f)
    t.write_text("\n".join(L) + "\n")
    s.update(anchors_sha256=hashlib.sha256(t.read_bytes()).hexdigest())
    sj.write_text(json.dumps(s, indent=1))
    with pytest.raises(SystemExit, match="inconsistent"):
        run(["report", t, "--out", tmp_path / "rep2"])
