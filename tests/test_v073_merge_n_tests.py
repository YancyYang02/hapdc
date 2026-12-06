"""hapdc 0.7.3: merge keeps the shards' genome-wide Bonferroni family."""
import csv
import json
import shutil

import fixture071 as F
from hapdc import cli


def shards(tmp_path, n_tests=None):
    """Copy the fixture's two per-chromosome shards into one directory each."""
    A = F.analysis()
    dirs = []
    for ch in ("1", "2"):
        d = tmp_path / ("sh" + ch)
        d.mkdir()
        F.copy_shard(A["ms"][ch], d)
        if n_tests is not None:
            sj = d / "y.summary.json"
            s = json.loads(sj.read_text())
            s["n_tests_bonf"] = n_tests
            s["n_tests_source"] = "--n-tests"
            s["threshold_bonf"] = 0.05 / n_tests
            sj.write_text(json.dumps(s, indent=1))
        dirs.append(d)
    return [str(d / "y.anchors.tsv") for d in dirs]


def run(tables, out, extra=()):
    return cli.main(["merge", str(out), *tables, *extra])


def summary(out):
    return json.loads((out.parent / (out.name + ".summary.json")).read_text())


def rows(p):
    p = str(p)
    if not p.endswith(".tsv"):
        p += ".anchors.tsv"
    return list(csv.DictReader(open(p), delimiter="\t"))


def test_merge_inherits_the_shards_n_tests(tmp_path):
    N = 5000
    tabs = shards(tmp_path, n_tests=N)
    out = tmp_path / "m"
    assert run(tabs, out) == 0
    s = summary(out)
    assert s["n_tests_bonf"] == N
    assert s["n_tests_source"] == "shards (ms --n-tests)"
    assert abs(s["threshold_bonf"] - 0.05 / N) < 1e-18
    # the merged significance column follows the inherited threshold, not the
    # merged anchor count
    R = rows(out)
    assert [r["sig_bonf"] for r in R] == [str(int(float(r["P"]) < 0.05 / N)) for r in R]
    assert s["n_sig"] == sum(1 for r in rows(out) if float(r["P"]) < 0.05 / N)
    # the regression: the same shards merged without the recorded family would
    # be judged at 0.05 / (merged anchors), a looser threshold
    loose = 0.05 / len(R)
    assert loose > 0.05 / N
    # fixture: one anchor passes the loose threshold but not the genome-wide one
    assert sum(float(r["P"]) < loose for r in R) == 1
    assert s["n_sig"] == 0
    # a per-shard call with the same family already agreed with this
    for t in tabs:
        d = json.loads(open(t[:-len(".anchors.tsv")] + ".summary.json").read())
        assert d["n_tests_bonf"] == N and abs(d["threshold_bonf"] - 0.05 / N) < 1e-18


def test_merge_without_shard_n_tests_still_uses_the_anchor_count(tmp_path):
    tabs = shards(tmp_path)
    out = tmp_path / "m"
    assert run(tabs, out) == 0
    s = summary(out)
    assert s["n_tests_source"] == "anchors merged"
    assert s["n_tests_bonf"] == len(rows(out))


def test_explicit_merge_n_tests_must_match_the_shards(tmp_path):
    tabs = shards(tmp_path, n_tests=5000)
    out = tmp_path / "m"
    try:
        run(tabs, out, ["--n-tests", "4000"])
    except SystemExit as e:
        assert "contradicts" in str(e)
    else:
        raise AssertionError("a contradicting --n-tests was accepted")
    assert not out.exists()
    assert run(tabs, out, ["--n-tests", "5000"]) == 0
    assert summary(out)["n_tests_source"] == "--n-tests"


def test_shards_with_different_n_tests_are_refused(tmp_path):
    tabs = shards(tmp_path, n_tests=5000)
    sj = tmp_path / "sh2" / "y.summary.json"
    s = json.loads(sj.read_text())
    s["n_tests_bonf"] = 4000
    sj.write_text(json.dumps(s, indent=1))
    out = tmp_path / "m"
    try:
        run(tabs, out)
    except SystemExit as e:
        assert "different genome-wide --n-tests" in str(e)
    else:
        raise AssertionError("shards of different families were merged")
    assert not out.exists()


def test_mixture_of_fixed_and_scanned_shards_is_refused(tmp_path):
    tabs = shards(tmp_path, n_tests=5000)
    sj = tmp_path / "sh2" / "y.summary.json"
    s = json.loads(sj.read_text())
    s["n_tests_source"] = "anchors scanned"
    sj.write_text(json.dumps(s, indent=1))
    out = tmp_path / "m"
    # 0.7.4: "anchors scanned" with a family larger than the shard's anchors is
    # an inconsistent summary and is refused as such
    try:
        run(tabs, out)
    except SystemExit as e:
        assert "inconsistent" in str(e)
    else:
        raise AssertionError("an inconsistent summary was merged")
    # a genuine mixture: shard 2 scanned with its own anchor count
    s["n_tests_bonf"] = s["n_anchors"]; s["threshold_bonf"] = 0.05 / s["n_anchors"]
    sj.write_text(json.dumps(s, indent=1))
    try:
        run(tabs, out)
    except SystemExit as e:
        assert "some inputs carry a fixed" in str(e)
    else:
        raise AssertionError("a mixture of family definitions was merged")
    assert not out.exists()


def test_merged_summary_counts_lead_components(tmp_path):
    tabs = shards(tmp_path, n_tests=5000)
    out = tmp_path / "m"
    assert run(tabs, out) == 0
    s = summary(out)
    cnt = s["lead_component_sig"]
    assert set(cnt) == {"SNP", "A_joint", "CELL_F", "SACAT", "NADD_F", "MODEMAX"}
    assert sum(cnt.values()) == s["n_sig"]
    thr = s["threshold_bonf"]
    for c, k in cnt.items():
        assert k == sum(1 for r in rows(out) if float(r["P"]) < thr and r["lead_component"] == c)
