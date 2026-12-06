"""hapdc 0.7.8: the dominance table's printed q must not contradict its own call.

`nonadditive` is `q_DOM1 < --dominance-fdr`, and both cells used to print at
`%.6g`: a q of 0.05000002 against a level of 0.05 was written `0.05` beside
`nonadditive = 0`, and 0.049999998 was written `0.05` beside `nonadditive = 1`.
Either way the row read as a contradiction and no reader could re-derive the
call from the row. pDOM1 is written exactly with q so the printed pair still
reconstructs the BH call.
"""
import csv
import json
import os
import re
from types import SimpleNamespace

import pytest

import fixture071 as F
from hapdc import cli, lrd as LR

EDGE_ABOVE = 0.05000002      # vs a level of 0.05: not non-additive
EDGE_BELOW = 0.049999998     # vs a level of 0.05: non-additive


def run(argv):
    try:
        return cli.main([str(x) for x in argv])
    finally:
        cli._MS_CTX.clear()


def _row(p, q, call):
    r = [""] * len(LR.COLS)
    i = LR.COLS.index
    r[i("locus")] = "1:1000-1200"
    r[i("chrom")] = "1"
    r[i("start")] = 1000.0
    r[i("end")] = 1200.0
    r[i("lead_start")] = 1100.0
    r[i("reproduced")] = True
    r[i("lrd_testable")] = 1
    r[i("pA")] = 0.4
    r[i("pDOM1")] = p
    r[i("q_DOM1")] = q
    r[i("nonadditive")] = call
    r[i("P")] = p
    r[i("k")] = 0.5
    r[i("k_lo")] = 0.1
    r[i("k_hi")] = 0.9
    r[i("bh_n")] = 2
    r[i("bh_scope")] = LR.BH_SCOPE_ALL
    return r


def _write(tmp_path, rows, monkeypatch):
    """Write a dominance table whose rows come back exactly as given."""
    monkeypatch.setattr(LR, "finish", lambda good, B, fdr, joint=True: list(rows))
    monkeypatch.setattr(cli, "_provenance", lambda *a, **k: {})
    d = tmp_path / "dom"
    d.mkdir()
    a = SimpleNamespace(data=str(d), dominance=os.path.join(str(d), "x.anchors.tsv"),
                        dominance_gap=0, seed=1, dominance_fdr=0.05)
    recs = [dict(chrom="1", lead_start=1100.0, reproduced=True)]
    cli._write_dominance(a, str(d), "y", recs, dict(n=1, n_table=1, B=20, stat="M",
                                                    chroms=["1"]))
    return list(csv.DictReader(open(d / "y.dominance.tsv"), delimiter="\t"))


# ------------------------------------------------- the printed q against its call
def test_q_just_above_the_level_prints_above_it(tmp_path, monkeypatch):
    # 0.7.7 wrote this row's q as "0.05" beside nonadditive = 0
    assert "%.6g" % EDGE_ABOVE == "0.05"
    r = _write(tmp_path, [_row(EDGE_ABOVE, EDGE_ABOVE, 0)], monkeypatch)[0]
    assert float(r["q_DOM1"]) == EDGE_ABOVE
    assert float(r["q_DOM1"]) > 0.05
    assert r["nonadditive"] == "0"
    assert r["q_DOM1"] != "0.05"
    assert float(r["pDOM1"]) == EDGE_ABOVE


def test_q_just_below_the_level_prints_below_it(tmp_path, monkeypatch):
    # 0.7.7 wrote this row's q as "0.05" beside nonadditive = 1
    assert "%.6g" % EDGE_BELOW == "0.05"
    r = _write(tmp_path, [_row(EDGE_BELOW, EDGE_BELOW, 1)], monkeypatch)[0]
    assert float(r["q_DOM1"]) == EDGE_BELOW
    assert float(r["q_DOM1"]) < 0.05
    assert r["nonadditive"] == "1"
    assert float(r["pDOM1"]) == EDGE_BELOW


# ------------------------------------------------------- structural guards
def test_the_call_columns_are_exact():
    """A column a rule reads must round-trip; the merge and the scan share the set."""
    assert {"pDOM1", "q_DOM1"} <= set(cli.EXACT_CELLS)
    for v in (EDGE_ABOVE, EDGE_BELOW, 1e-300, 0.1 + 0.2):
        assert float(cli._fmt_cell(v, "q_DOM1" in cli.EXACT_CELLS)) == v


def test_both_writers_use_the_exact_set():
    """`_write_dominance` and `dominance-merge` must both format through EXACT_CELLS;
    a second float writer would silently reintroduce the short form."""
    for fn in (cli._write_dominance, cli.cmd_dominance_merge):
        src = open(fn.__code__.co_filename, encoding="utf8").read()
        body = src[src.index("def %s(" % fn.__name__):]
        body = body[:body.index("\ndef ", 10)] if "\ndef " in body[10:] else body
        writers = [ln for ln in body.splitlines() if "_fmt_cell(" in ln and "def " not in ln]
        assert writers, fn.__name__
        for ln in writers:
            assert "EXACT_CELLS" in ln or "k_ in EXACT_CELLS" in body, (fn.__name__, ln.strip())


# --------------------------------------------------------- a real toy run
def test_a_real_run_never_contradicts_itself(tmp_path):
    A = F.analysis()
    tab, _sj = F.copy_shard(A["ms"]["all"], tmp_path / "src")
    d = tmp_path / "real"
    rc = run(["ms", A["prep"], d, 0, "--dominance", tab, "--dominance-boot", 20,
              "--dominance-gap", 0] + F.MS_OPTS)
    assert rc in (0, 1)
    js = json.loads((d / "y.dominance.json").read_text())
    fdr = float(js["fdr"])
    rows = [r for r in csv.DictReader(open(d / "y.dominance.tsv"), delimiter="\t")
            if r["reproduced"] in ("True", "1", "true")]
    assert rows
    for r in rows:
        if r["q_DOM1"].strip() in ("", "nan"):
            continue
        q = float(r["q_DOM1"])
        assert (q < fdr) == (r["nonadditive"] == "1"), r
        assert float(r["pDOM1"]) == pytest.approx(q, rel=0, abs=1e-12) or q >= float(r["pDOM1"])
