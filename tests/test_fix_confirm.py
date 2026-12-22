"""Tests for fix_confirm.py: it reproduces all four rounds of the case study exactly when its functions replace
those in investigate.py, matches the worked examples of the Eon paper, and refuses bad input.
Run: python3 -B test_fix_confirm.py"""
from conftest import load_study
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import flaky_fix_check as fc  # noqa: E402
iv = load_study()  # noqa: E402

RESULTS = json.load(open(os.path.join(HERE, "results.json")))["results"]
PATCHED = ("estimate", "passes_for_rate", "passes_beta", "required_passes", "binom_pmf", "false_confirm_exact",
           "wilson", "n_table", "lg", "fit_prior")


def strip(d):
    return {k: v for k, v in d.items() if k != "seconds"}


def run_with_tool(rid):
    saved = {n: getattr(iv, n) for n in PATCHED}
    try:
        for n in PATCHED:
            setattr(iv, n, getattr(fc, n))
        iv.SCALE = 1.0
        out = iv.ROUNDS[rid](np.random.default_rng([iv.SEED, int(rid[1])]))
    finally:
        for n, f in saved.items():
            setattr(iv, n, f)
    return iv._clean(out)


class Reproduces(unittest.TestCase):
    def test_R1(self):
        self.assertEqual(strip(run_with_tool("R1")), strip(RESULTS["R1"]))

    def test_R2(self):
        self.assertEqual(strip(run_with_tool("R2")), strip(RESULTS["R2"]))

    def test_R3(self):
        self.assertEqual(strip(run_with_tool("R3")), strip(RESULTS["R3"]))

    def test_R4(self):
        self.assertEqual(strip(run_with_tool("R4")), strip(RESULTS["R4"]))


class PaperExamples(unittest.TestCase):
    def test_worked_examples(self):
        self.assertEqual(fc.required_passes(2, 13), 18)      # backup test, p = 2/13
        self.assertEqual(fc.required_passes(1, 29), 86)      # S3 test, 1 of 29 runs
        self.assertEqual(fc.passes_for_rate(1 / 76), 227)
        self.assertEqual(fc.passes_for_rate(0.5), 5)
        self.assertEqual(fc.passes_for_rate(0.1), 29)
        self.assertEqual(fc.passes_for_rate(0.05), 59)
        self.assertEqual(fc.required_passes(1, 1), 3)        # p = 1: the floor of three passes

    def test_beta_equals_uniform_drop_first(self):
        for f, r in [(1, 2), (1, 10), (3, 10), (5, 30), (1, 60)]:
            self.assertEqual(fc.required_passes(f, r, "beta"), fc.required_passes(f, r, "eb", prior=(1.0, 1.0)))

    def test_known_rate_bound(self):
        for p in (0.01, 0.05, 0.2):
            self.assertLessEqual((1 - p) ** fc.passes_for_rate(p), 0.05)


class Decisions(unittest.TestCase):
    def test_statuses(self):
        pr = (0.4, 4.0)
        d = fc.confirm([1, 0, 1, 0, 0, 0], [0] * 5, prior=pr)
        self.assertEqual(d.status, "needs more runs")
        n = d.n
        self.assertEqual(fc.confirm([1, 0, 1, 0, 0, 0], [0] * n, prior=pr).status, "confirmed")
        self.assertEqual(fc.confirm([1, 0, 1, 0, 0, 0], [0, -1, 0, 1, 0], prior=pr).status, "failed again")
        self.assertEqual(fc.confirm([1, 0, 1, 0, 0, 0], [0, -1, 0, 1], prior=pr).passes, 2)
        self.assertIn("CONFIRMED", fc.confirm([1, 0, 1, 0, 0, 0], [0] * n, prior=pr).summary())

    def test_cannot_confirm_heavy_tail(self):
        d = fc.confirm([1, 0], [0] * 10, prior=(0.05, 50.0))
        self.assertEqual(d.status, "cannot confirm")

    def test_warnings(self):
        self.assertTrue(any("overstates" in w for w in fc.confirm([1, 0, 0], [0], method="plugin").warnings))
        burst = [0] * 50 + [1, 1, 1, 1] + [0] * 50 + [1, 1, 1] + [0] * 40
        self.assertTrue(any("cluster" in w for w in fc.confirm([1, 0, 0, 0, 0], [0], method="beta",
                                                               history=burst).warnings))

    def test_fit_prior_recovers_mean(self):
        rng = np.random.default_rng(1)
        p = rng.beta(0.8, 8.0, 3000)
        a, b = fc.fit_prior(rng.binomial(200, p), 200)
        self.assertAlmostEqual(a / (a + b), 0.8 / 8.8, delta=0.02)


class BadInput(unittest.TestCase):
    def test_required_passes(self):
        for f, r in [(0, 5), (6, 5), (1, 0), (1.0, 5)]:
            with self.assertRaises(ValueError):
                fc.required_passes(f, r)
        with self.assertRaises(ValueError):
            fc.required_passes(1, 5, "nope")
        with self.assertRaises(ValueError):
            fc.required_passes(1, 5, "eb")
        with self.assertRaises(ValueError):
            fc.required_passes(1, 5, "eb", prior=(0, 1))
        with self.assertRaises(ValueError):
            fc.required_passes(1, 5, alpha=1.5)

    def test_confirm(self):
        with self.assertRaises(ValueError):
            fc.confirm([0, 1], [0], prior=(1, 1))
        with self.assertRaises(ValueError):
            fc.confirm([], [0], prior=(1, 1))
        with self.assertRaises(ValueError):
            fc.confirm([1, 2], [0], prior=(1, 1))
        with self.assertRaises(ValueError):
            fc.confirm([1], [0, 2], prior=(1, 1))
        with self.assertRaises(ValueError):
            fc.confirm([1], [0], method="other")

    def test_fit_prior(self):
        with self.assertRaises(ValueError):
            fc.fit_prior(np.array([1, 2, 3]), 200)
        with self.assertRaises(ValueError):
            fc.fit_prior(np.array([300] * 20), 200)
        with self.assertRaises(ValueError):
            fc.fit_prior(np.array([-1] + [2] * 20), 200)
        with self.assertRaises(ValueError):
            fc.fit_prior(np.array([0.5] * 20), 200)
        with self.assertRaises(ValueError):
            fc.check_clustering([0, 1, 2])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            runs = os.path.join(d, "runs.csv")
            hist = os.path.join(d, "history.csv")
            rng = np.random.default_rng(2)
            with open(hist, "w") as fh:
                fh.write("test,runs,failures\n")
                for i, k in enumerate(rng.binomial(200, rng.beta(0.5, 6, 200))):
                    fh.write(f"t{i},200,{k}\n")
            with open(runs, "w") as fh:
                fh.write("fix,phase,result\n")
                fh.write("a,window,fail\na,window,pass\na,window,fail\na,after,pass\na,after,fail\n")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(fc._cli([runs, "--history", hist]), 0)
            self.assertIn("FAILED AGAIN", out.getvalue())
            with open(runs, "w") as fh:
                fh.write("fix,phase,result\na,during,fail\n")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(fc._cli([runs, "--history", hist]), 2)
                self.assertEqual(fc._cli([runs]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=1)
