"""CLI regression for the opt-in Linux fork scheduler. Uses synthetic data only."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from fixture071 import make_data
from hapdc import cli


def call(root, args, env=None):
    e = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
    e.update(env or {})
    return subprocess.run([sys.executable, "-m", "hapdc.cli", *map(str, args)], cwd=root, env=e,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)


class AnchorSchedulerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="hapdc_anchor_cli_")
        cls.d = Path(cls.tmp.name)
        vcf, ph, cls.cv = make_data(cls.d, n=96, m_per=54, seed=11)
        cls.prep = cls.d / "prep"
        p = call(ROOT, ["prep", vcf, "auto", ph, cls.prep, "--grm-thin", 1])
        if p.returncode:
            raise RuntimeError(p.stdout + p.stderr)

    @classmethod
    def tearDownClass(cls):
        # Embedded cli.main retains its last prep mmap on Windows, as in fixture071.
        cli._MS_CTX.clear()
        cls.tmp.cleanup()

    def scan(self, name, opts=(), src=ROOT, more=(), env=None):
        out = self.d / name
        args = ["ms", self.prep, out, 0, "--jobs", 1, "--threads", 1,
                "--anchor-min", 6, "--chunk", 2, "--covar", self.cv, *more, *opts]
        r = call(src, args, env)
        self.assertEqual(r.returncode, 0, msg=r.stderr + r.stdout)
        b = (out / "y.anchors.tsv").read_bytes()
        t = json.loads((out / "y.summary.json").read_text())
        for nonstat in ("elapsed_s", "provenance"):
            t.pop(nonstat, None)
        rows = list(csv.DictReader(io.StringIO(b.decode()), delimiter="\t"))
        self.assertEqual(len(rows), t["n_anchors"])
        self.assertEqual(t["n_sig"], sum(int(row["sig_bonf"]) for row in rows))
        self.assertGreaterEqual(len(rows), 4)
        self.assertTrue(all(v in rows[0] for v in ("P_nonadditive", "lead_component", "P_MODEMAX",
                                                    "first_marker", "last_marker", "testable")))
        return b, t, r.stderr

    def assert_release_parity(self, a, b):
        self.assertEqual(a[0], b[0])
        aa, bb = a[1].copy(), b[1].copy()
        for stats in (aa, bb):
            stats.pop("hapdc_version", None)
            fingerprint = stats["fingerprint"].copy()
            fingerprint.pop("hapdc_version", None)
            stats["fingerprint"] = fingerprint
        self.assertEqual(aa, bb)

    def test_default_explicit_and_release(self):
        natural = self.scan("default")
        explicit = self.scan("explicit", ("--anchor-jobs", 1))
        self.assertEqual(natural[:2], explicit[:2])
        ref = os.getenv("HAPDC_REFERENCE_SRC")
        if ref:
            release = self.scan("legacy", src=Path(ref).resolve())
            self.assert_release_parity(natural, release)
            import hashlib
            print("release/dev byte-identical anchors: n=%d SHA256=%s" %
                  (natural[1]["n_anchors"], hashlib.sha256(natural[0]).hexdigest()), flush=True)

    def test_cli_invalid_requests_before_input_or_output(self):
        for code, err in [(["--anchor-jobs", 0], "at least 1"),
                          (["--anchor-jobs", 2, "--jobs", 2], "choose one parallel axis"),
                          (["--anchor-jobs", 2, "--threads", 2], "--threads 1"),
                          (["--anchor-jobs", 2, "--dominance", "fake"], "not --dominance"),
                          (["--anchor-jobs", 2, "--chunk", 0], "--chunk must")]:
            out = self.d / "must_not_exist"
            p = call(ROOT, ["ms", "no_prep", out, 0, *code])
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(err, p.stderr)
            self.assertFalse(out.exists())

    def test_request_is_explicit_on_nonlinux(self):
        if sys.platform.startswith("linux"):
            self.skipTest("non-Linux policy")
        p = call(ROOT, ["ms", "no_prep", self.d / "no_data", 0, "--anchor-jobs", 2])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("requires Linux fork", p.stderr)

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux fork")
    def test_forked_scan_matches_reference_and_slurm_cap(self):
        sel = ["--chrom", "1", "--n-tests", 100]
        serial = self.scan("serial", more=sel)
        env = {"SLURM_CPUS_PER_TASK": "2"}
        parallel = self.scan("fork", ("--anchor-jobs", 99), more=sel, env=env)
        self.assertEqual(parallel[:2], serial[:2])
        with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}):
            self.assertIn("%d worker(s)" % cli._anchor_cpu_budget(), parallel[2])
        # An allocation of only one CPU correctly selects serial execution.
        limited = self.scan("cap1", ("--anchor-jobs", 7), more=sel, env={"SLURM_CPUS_PER_TASK": "1"})
        self.assertIn("1 worker(s)", limited[2])
        self.assertEqual(limited[:2], serial[:2])
        ref = os.getenv("HAPDC_REFERENCE_SRC")
        if ref:
            self.assert_release_parity(parallel, self.scan("serial_linux_ref", src=Path(ref), more=sel))

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux fork")
    def test_whole_genome_loco_with_covariate(self):
        opts = ["--kernel", "A", "--loco"]
        s = self.scan("loco_serial", more=opts)
        p = self.scan("loco_fork", ("--anchor-jobs", 2), more=opts)
        self.assertEqual(s[:2], p[:2])

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux fork")
    def test_abrupt_worker_exit_is_reported(self):
        from concurrent.futures.process import BrokenProcessPool
        from types import SimpleNamespace
        def stop(*args):
            os._exit(19)
        with patch.object(cli, "_anchor_cpu_budget", return_value=2), patch.object(cli, "_ms_anchor_block", stop):
            with self.assertRaises(BrokenProcessPool):
                cli._parallel_anchor_rows(None, [None, None], "22", None, None,
                                          SimpleNamespace(chunk=1, anchor_jobs=2))
            self.assertIsNone(cli._ANCHOR_CTX)

    def test_slots_and_stale_process_state(self):
        with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "1"}):
            self.assertEqual(cli._anchor_cpu_budget(), 1)
        # Simulate state left by the released chromosome pool in a long-lived caller.
        cli._MS_CTX["blas"] = 28
        seen = []
        real = cli._ms_chrom
        def inspect(ch):
            seen.append(cli._MS_CTX.get("blas"))
            return real(ch)
        with patch.object(cli, "_ms_chrom", inspect):
            rc = cli.main(["ms", str(self.prep), str(self.d / "reused"), "0", "--jobs", "1",
                           "--threads", "1", "--chunk", "2", "--anchor-min", "6"])
        self.assertEqual(rc, 0)
        self.assertTrue(seen)
        self.assertTrue(all(x in (None, 1) for x in seen))


if __name__ == "__main__":
    unittest.main(verbosity=2)
