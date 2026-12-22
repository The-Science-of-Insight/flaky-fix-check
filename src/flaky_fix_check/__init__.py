"""fix_confirm 0.1.0: decide whether a merged fix for an intermittently failing test has held.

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
"""
import csv
import math
import sys

import numpy as np

__version__ = "0.1.0"
ALPHA = 0.05
MIN_PASSES = 3
BETA_CAP = 100000
METHODS = ("plugin", "cautious", "beta", "drop_first", "eb")


def _lbeta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def estimate(f, r, method="plugin"):
    """Failure rate used by the plug-in rules: f / r (plugin) or f / (r + 1) (cautious)."""
    if method == "plugin":
        return f / r
    if method == "cautious":
        return f / (r + 1)
    raise ValueError(f"unknown method {method}")


def passes_for_rate(p, alpha=ALPHA, floor=MIN_PASSES):
    """Smallest n >= floor with (1 - p)^n <= alpha; floor when p >= 1; None (never) when p <= 0."""
    if p >= 1:
        return floor
    if p <= 0:
        return None
    return max(floor, int(math.ceil(math.log(alpha) / math.log1p(-p) - 1e-12)))


def passes_beta(a, b, alpha=ALPHA, floor=MIN_PASSES, cap=BETA_CAP):
    """Smallest n >= floor with B(a, b + n) / B(a, b) <= alpha (E[(1 - p)^n] for p ~ Beta(a, b)); None above cap."""
    lb = _lbeta(a, b)
    la = math.log(alpha)
    if _lbeta(a, b + floor) - lb <= la:
        return floor
    lo, hi = floor, floor
    while _lbeta(a, b + hi) - lb > la:
        lo, hi = hi, hi * 2
        if hi > cap:
            return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _lbeta(a, b + mid) - lb <= la:
            hi = mid
        else:
            lo = mid
    return hi


def required_passes(f, r, method="plugin", alpha=ALPHA, floor=MIN_PASSES, prior=None):
    """Later passes with no recurrence needed to confirm the fix; None when the rule cannot decide."""
    if not (isinstance(f, (int, np.integer)) and isinstance(r, (int, np.integer))) or r < 1 or not 1 <= f <= r:
        raise ValueError("need whole numbers with 1 <= f <= r")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if method in ("plugin", "cautious"):
        return passes_for_rate(estimate(f, r, method), alpha, floor)
    if method == "beta":
        return passes_beta(f, r - f + 1, alpha, floor)
    if method == "drop_first":
        if r == 1:
            return None
        return passes_for_rate((f - 1) / (r - 1), alpha, floor)
    if method == "eb":
        if prior is None:
            raise ValueError("eb needs prior=(a, b); fit one with fit_prior()")
        a, b = prior
        if not (a > 0 and b > 0):
            raise ValueError("prior parameters must be positive")
        return passes_beta(a + f - 1, b + (r - 1) - (f - 1), alpha, floor)
    raise ValueError(f"unknown method {method}")


def binom_pmf(n, p):
    k = np.arange(n + 1)
    lg_ = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k])
    with np.errstate(divide="ignore"):
        return np.exp(lg_ + k * np.log(p) + (n - k) * np.log1p(-p)) if 0 < p < 1 else (k == (0 if p == 0 else n)) * 1.0


def false_confirm_exact(p, r, method="plugin", alpha=ALPHA, prior=None):
    """Exact chance that a fix that changed nothing (true rate p before and after, independent runs) is confirmed
    after a window of r runs, with the mean passes required. Use it to see what a rule does at your rates."""
    pmf = binom_pmf(r - 1, p)
    fc, en, never = 0.0, 0.0, 0.0
    for k, w in enumerate(pmf):
        n = required_passes(1 + k, r, method, alpha, prior=prior)
        if n is None:
            never += w
            continue
        fc += w * (1 - p) ** n
        en += w * n
    return {"false_confirm": fc, "never_confirms": never, "mean_passes": en / max(1e-300, 1 - never)}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def n_table(r_max, method, alpha=ALPHA, prior=None):
    """Required passes for every (f, r) with 1 <= f <= r <= r_max; -1 for never."""
    t = np.full((r_max + 1, r_max + 1), -1, dtype=np.int64)
    for r in range(1, r_max + 1):
        for f in range(1, r + 1):
            n = required_passes(f, r, method, alpha, prior=prior)
            t[f, r] = -1 if n is None else n
    return t


_LG = np.frompyfunc(math.lgamma, 1, 1)


def lg(x):
    return np.asarray(_LG(np.asarray(x, dtype=float)), dtype=float)


def fit_prior(counts, runs, grid=61):
    """Fit Beta(a, b) to per-test failure counts over `runs` history runs: maximum likelihood of a zero-truncated
    beta-binomial on tests that failed at least once. Needs at least 10 such tests."""
    k = np.asarray(counts)
    if k.ndim != 1 or k.size == 0 or not np.issubdtype(k.dtype, np.integer) or np.any(k < 0):
        raise ValueError("counts must be a 1-d array of non-negative whole numbers")
    if not (isinstance(runs, (int, np.integer)) and runs >= 1):
        raise ValueError("runs must be a positive whole number")
    k = k.astype(np.int64)
    k = k[k >= 1]
    if k.size < 10:
        raise ValueError("need at least 10 tests that failed at least once to fit a prior")
    if np.any(k > runs):
        raise ValueError("a count exceeds the number of runs")
    vals, n_k = np.unique(k, return_counts=True)

    def ll(la, lb):
        a, b = np.exp(la)[:, None], np.exp(lb)[None, :]
        A, B = a[..., None], b[..., None]
        lbab = lg(A) + lg(B) - lg(A + B)
        logp = lg(vals + A) + lg(runs - vals + B) - lg(runs + A + B) - lbab
        logp0 = lg(A) + lg(runs + B) - lg(runs + A + B) - lbab
        return (n_k * (logp - np.log1p(-np.exp(logp0)))).sum(-1)

    la, lb = np.linspace(-3, 3, grid), np.linspace(-1, 8, grid)
    L = ll(la, lb)
    i, j = np.unravel_index(np.argmax(L), L.shape)
    da, db = la[1] - la[0], lb[1] - lb[0]
    la2, lb2 = np.linspace(la[i] - da, la[i] + da, grid), np.linspace(lb[j] - db, lb[j] + db, grid)
    L2 = ll(la2, lb2)
    i, j = np.unravel_index(np.argmax(L2), L2.shape)
    return float(np.exp(la2[i])), float(np.exp(lb2[j]))


def check_clustering(results):
    """Lag-one check on a test's own run history (1 = failed, 0 = passed): how much more often a failure follows a
    failure than failures occur overall. A ratio well above 1 means failures come in bursts, where every rule in
    the case study confirmed unchanged fixes too often. Returns (ratio or None, number of failures)."""
    x = np.asarray(results)
    if x.ndim != 1 or not np.isin(x, (0, 1)).all():
        raise ValueError("results must be a 1-d sequence of 0 and 1")
    nf = int(x.sum())
    if nf < 3 or x.size < 20:
        return None, nf
    base = x.mean()
    prev = x[:-1] == 1
    after = x[1:][prev].mean() if prev.any() else 0.0
    return float(after / base), nf


class Decision:
    def __init__(self, status, f, r, n, passes, method, alpha, prior, warnings):
        self.status, self.f, self.r, self.n, self.passes = status, f, r, n, passes
        self.method, self.alpha, self.prior, self.warnings = method, alpha, prior, warnings

    @property
    def confirmed(self):
        return self.status == "confirmed"

    def summary(self):
        need = "cannot be reached" if self.n is None else f"{self.n}"
        s = (f"{self.status.upper()}: {self.f} failure(s) with the original error in {self.r} window run(s); "
             f"passes needed {need}, passes so far {self.passes} (method {self.method}, alpha {self.alpha:g})")
        return s + "".join(f"\n  warning: {w}" for w in self.warnings)


def confirm(window, after, method="eb", prior=None, alpha=ALPHA, history=None):
    """Decide a merged fix. window: outcomes from the error's first failing run to the merge, in order, as 1
    (failed with the original error) or 0 (anything else); its first entry must be 1. after: outcomes after the
    merge, in order, as 1 (the original error returned), 0 (passed) or -1 (failed with another error: neither).
    history: optional 0/1 run history of the test for the clustering warning."""
    w = np.asarray(window)
    a = np.asarray(after) if len(after) else np.zeros(0, dtype=int)
    if w.ndim != 1 or w.size == 0 or not np.isin(w, (0, 1)).all():
        raise ValueError("window must be a non-empty 1-d sequence of 0 and 1")
    if w[0] != 1:
        raise ValueError("the window must start at the error's first failing run (first entry 1)")
    if a.ndim != 1 or not np.isin(a, (-1, 0, 1)).all():
        raise ValueError("after must be a 1-d sequence of -1, 0 and 1")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    f, r = int(w.sum()), int(w.size)
    n = required_passes(f, r, method, alpha, prior=prior)
    warns = []
    if method in ("plugin", "cautious"):
        warns.append("the window starts at a failure, so f / r overstates rare errors; in the case study this rule "
                     "confirmed unchanged fixes far above alpha; prefer eb")
    if method == "beta":
        warns.append("beta uses a uniform prior; above alpha in the case study unless fixes reach the queue in "
                     "proportion to their failure rate")
    if r < 5:
        warns.append("short window (fewer than 5 runs): the rate estimate rests mostly on the prior")
    if history is not None:
        ratio, nf = check_clustering(history)
        if ratio is not None and ratio > 2:
            warns.append(f"failures cluster in this test's history (a failure follows a failure {ratio:.1f} times as "
                         "often as chance); with bursts every rule in the case study confirmed unchanged fixes "
                         "too often")
    if np.any(a == 1):
        return Decision("failed again", f, r, n, int((a[:int(np.argmax(a == 1))] == 0).sum()), method, alpha,
                        prior, warns)
    passes = int((a == 0).sum())
    if n is None:
        return Decision("cannot confirm", f, r, None, passes, method, alpha, prior,
                        warns + ["no number of passes within the cap meets alpha for this window"])
    return Decision("confirmed" if passes >= n else "needs more runs", f, r, n, passes, method, alpha, prior, warns)


def _cli(argv):
    import argparse
    ap = argparse.ArgumentParser(description="Decide whether merged fixes of intermittent test failures held.")
    ap.add_argument("runs")
    ap.add_argument("--history")
    ap.add_argument("--method", default="eb", choices=METHODS)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--prior", help="a,b instead of --history")
    ns = ap.parse_args(argv)
    try:
        prior = None
        if ns.prior:
            prior = tuple(float(x) for x in ns.prior.split(","))
            if len(prior) != 2:
                raise ValueError("--prior needs a,b")
        elif ns.history:
            with open(ns.history, newline="") as fh:
                rows = list(csv.DictReader(fh))
            if not rows:
                raise ValueError("history file is empty")
            runs = {int(x["runs"]) for x in rows}
            if len(runs) != 1:
                raise ValueError("history: every test must have the same number of runs")
            prior = fit_prior(np.array([int(x["failures"]) for x in rows]), runs.pop())
        if ns.method == "eb" and prior is None:
            raise ValueError("method eb needs --history or --prior")
        fixes = {}
        code = {"fail": 1, "pass": 0, "other": -1}
        with open(ns.runs, newline="") as fh:
            run_rows = list(csv.DictReader(fh))
        for i, row in enumerate(run_rows, 2):
            ph, res = row.get("phase"), row.get("result")
            if ph not in ("window", "after") or res not in code or not row.get("fix"):
                raise ValueError(f"runs.csv line {i}: need fix, phase window|after, result fail|pass|other")
            if ph == "window" and res == "other":
                res = "pass"
            fixes.setdefault(row["fix"], {"window": [], "after": []})[ph].append(code[res])
        if not fixes:
            raise ValueError("runs file has no rows")
        for fx, d in fixes.items():
            print(f"{fx}: " + confirm(d["window"], d["after"], ns.method, prior, ns.alpha).summary())
    except (ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
