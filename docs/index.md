# flaky-fix-check

[![CI](https://github.com/The-Science-of-Insight/flaky-fix-check/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/flaky-fix-check/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-flaky-fix-check.svg)](https://pypi.org/project/soi-flaky-fix-check/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/flaky-fix-check/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, a published rerun rule confirmed unchanged fixes far above target.**

fix_confirm is a Python tool: given a test's runs from the error's first failure to the merge, its runs after the merge and the suite's failure history, it returns confirmed, failed again, needs more runs or cannot confirm, with warnings. Use it to decide when a fix for an intermittently failing test has held. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `fix_confirm`. Import it as `flaky_fix_check`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Agent systems case study (2026-12-17): [overview](https://insight.agenticstandardmodel.ai/agents/2026-12-17/case/) · [paper](https://insight.agenticstandardmodel.ai/agents/2026-12-17/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/agents/2026-12-17/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/agents/2026-12-17/case/graph/).

## Install

```bash
pip install soi-flaky-fix-check
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import flaky_fix_check
```

```bash
flaky-fix-check --help          # or: python -m flaky_fix_check --help
```

| Function |
|---|
| `estimate(f, r, method="plugin")` |
| `passes_for_rate(p, alpha=ALPHA, floor=MIN_PASSES)` |
| `passes_beta(a, b, alpha=ALPHA, floor=MIN_PASSES, cap=BETA_CAP)` |
| `required_passes(f, r, method="plugin", alpha=ALPHA, floor=MIN_PASSES, prior=None)` |
| `binom_pmf(n, p)` |
| `false_confirm_exact(p, r, method="plugin", alpha=ALPHA, prior=None)` |
| `wilson(k, n, z=1.959964)` |
| `n_table(r_max, method, alpha=ALPHA, prior=None)` |
| `lg(x)` |
| `fit_prior(counts, runs, grid=61)` |
| `check_clustering(results)` |
| `confirm(window, after, method="eb", prior=None, alpha=ALPHA, history=None)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
fix_confirm 0.1.0: decide whether a merged fix for an intermittently failing test has held.

A coding agent (or an engineer) merges a fix for a test that fails with one error in only some CI runs. One
pass after the merge is weak evidence. This tool counts the fix as confirmed only when the test has passed
enough later runs with no recurrence of that error, and sets "enough" so that a fix that changed nothing is
confirmed at no more than a stated rate (alpha, default 5%).

It packages the zero-failure success-run rule of the Eon production paper (Atlow and colleagues, 2026), with
the paper's variants and one of ours:

  plugin      p = f / r, n = max(3, ceil(ln alpha / ln(1 - p)))       (the paper's rule)
  cautious    p = f / (r + 1)                                           (the paper's first cautious variant)
  beta        p ~ Beta(f, r - f + 1), smallest n with E[(1 - p)^n] <= alpha  (the paper's second variant; it is
              the same as dropping the first failing run and using a uniform prior)
  drop_first  p = (f - 1) / (r - 1); cannot decide when no failure followed the first
  eb          (recommended) drop the first failing run, which was chosen because it failed, and combine the other
              r - 1 window runs with a Beta(a, b) prior fitted to the suite's own failure history (fit_prior)

f is the number of runs that failed with the original error in the window, which starts at the error's first
failing run (included) and ends at the merge; r is the number of runs in the window.

When to trust it. In our simulations (case study "hollow-checks", Agent Systems, 2026-12-17; not peer reviewed)
with runs that fail independently, the eb rule confirmed fixes that changed nothing in about 3% of cases (below
its 5% target) across 20 simulated suites, against about 27% for the plug-in rule when fixes were drawn from a
log-uniform mix of failure rates, and about 11% when fixes reach the queue in proportion to how often their test
fails (the beta variant was at its 5% target there within Monte Carlo error, 4.9% to 5.1%, not below
it, and about 9% on the plain mix).

When not to trust it.
  * Failures that come in bursts (outages, bad CI days, shared infrastructure): in our simulation with bursts
    every rule failed, eb included (about 11% instead of 5%). check_clustering() warns when a test's own history
    shows failures following failures more often than chance; this warning itself was not evaluated in the study.
  * Rare errors: with a heavy-tailed prior a fix whose error appeared once in a short window may need tens of
    thousands of passes, or more than the cap; the tool then answers "cannot confirm" rather than guess.
  * The prior must come from tests like the one being judged; a prior fitted on unrelated suites can be wrong in
    either direction. It was fitted in simulation only on tests that failed at least once in 200 runs.
  * A fix that only lowers the error's rate (for example halves it) is often confirmed: confirmation means "the
    error has not returned for n runs", not "the error is gone".
  * Never tested on real CI data.

Python API:
    from fix_confirm import confirm, fit_prior
    prior = fit_prior(failures_per_test, runs=200)          # from the suite's own history
    d = confirm(window=[1, 0, 0, 1, 0], after=[0] * 40, prior=prior)
    print(d.summary()); d.status                             # confirmed | failed again | needs more runs | cannot confirm

Command line (exit code 0 = ran, 2 = bad input):
    python fix_confirm.py runs.csv --history history.csv [--method eb] [--alpha 0.05]
    runs.csv: fix,phase,result   phase = window|after, result = fail|pass|other (in run order; the window's first
              row must be the error's first failure; "other" = failed with a different error: neither a pass nor a
              recurrence, as in the paper)
    history.csv: test,runs,failures   (per-test history used to fit the prior)
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/flaky-fix-check/](https://the-science-of-insight.github.io/flaky-fix-check/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
