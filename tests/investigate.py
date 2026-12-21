"""Active synthesis: our own investigation of one candidate, bounded at four rounds.

Agent Systems, issue of 2026-12-17, theme "hollow-checks" (checks around coding agents can pass while
verifying little; a statistical rerun rule makes merged fixes of intermittent test failures hold). Our own
simulations, not peer reviewed, not evidence for the theme's grade.

Opening question: when a coding agent's fix for an intermittently failing test is merged, how many later
passing runs should a team require before it counts the fix as confirmed, so that a fix that changed nothing
is confirmed at no more than a stated rate, and what does that cost in runs for fixes that work? We set no
expected answer. Each round's question was chosen after reading the previous round's result, and every round
is reported.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

Setting: a test fails with one error (one fingerprint) on each CI run with probability p, independently
unless stated. The error's first failing run opens a window; the fix is merged after r runs counted from and
including that first failing run, so the window holds f = 1 + Binomial(r - 1, p) failures. After the merge a
fix that changed nothing still fails at p; a fix that works never fails with that error. The production rule
from the Eon paper estimates p = f / r and requires n = max(3, ceil(ln 0.05 / ln(1 - p))) later passes with no
recurrence. A fix that changed nothing is wrongly confirmed when its first n later runs all pass. The functions
estimate(), required_passes() and false_confirm_exact() are the ones the tool fix_confirm.py packages; the
tests check that the tool reproduces them exactly.
"""
import json, math, sys, time
import numpy as np

SEED, SCALE = 20261217, 1.0
ALPHA = 0.05            # the rule's bound on confirming a fix that changed nothing
MIN_PASSES = 3          # the rule's floor
P_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
R_GRID = [2, 5, 10, 30, 100]
MIX_P = (0.005, 0.5)    # suite mix: p log-uniform on this range
MIX_R = (2, 60)         # suite mix: window length r uniform on these whole numbers
FOLLOW = 100            # the paper's longer follow-up, in runs


def _lbeta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def estimate(f, r, method="plugin"):
    """Failure rate used by the rule, from f failures with the original error in r runs counted from the first
    failing run (inclusive). plugin: f / r (the paper's rule). cautious: f / (r + 1) (the paper's first
    cautious variant)."""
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


def passes_beta(a, b, alpha=ALPHA, floor=MIN_PASSES, cap=100000):
    """Smallest n >= floor with E[(1 - p)^n] <= alpha for p ~ Beta(a, b), i.e. B(a, b + n) / B(a, b) <= alpha;
    None if no n up to cap qualifies."""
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
    """Later passes needed to confirm a fix, from f failures in r window runs (first failing run included).
    plugin and cautious: the paper's rule with p = f / r or f / (r + 1).
    beta: the paper's second cautious variant, p ~ Beta(f, r - f + 1).
    drop_first: plug-in from the runs after the first failing run, p = (f - 1) / (r - 1); never (None) when
    no further failure was seen.
    eb: our empirical-Bayes variant: drop the first failing run, which was selected because it failed, and
    combine the remaining r - 1 runs with a Beta(a, b) prior fitted to the suite's own history (prior=(a, b))."""
    if not (isinstance(f, (int, np.integer)) and isinstance(r, (int, np.integer))) or r < 1 or not 1 <= f <= r:
        raise ValueError("need whole numbers with 1 <= f <= r")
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
            raise ValueError("eb needs prior=(a, b)")
        a, b = prior
        return passes_beta(a + f - 1, b + (r - 1) - (f - 1), alpha, floor)
    raise ValueError(f"unknown method {method}")


def binom_pmf(n, p):
    k = np.arange(n + 1)
    lg = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k])
    with np.errstate(divide="ignore"):
        return np.exp(lg + k * np.log(p) + (n - k) * np.log1p(-p)) if 0 < p < 1 else (k == (0 if p == 0 else n)) * 1.0


def false_confirm_exact(p, r, method="plugin", alpha=ALPHA, prior=None):
    """Exact chance that a fix that changed nothing (rate p before and after) is confirmed, and the expected
    passes required, under independent runs: sum over f = 1 + Binomial(r - 1, p) of (1 - p)^n(f)."""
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


def draw_mix(rng, m):
    p = np.exp(rng.uniform(math.log(MIX_P[0]), math.log(MIX_P[1]), m))
    r = rng.integers(MIX_R[0], MIX_R[1] + 1, m)
    return p, r


def n_table(r_max, method, alpha=ALPHA, prior=None):
    """Required passes for every (f, r) with 1 <= f <= r <= r_max; -1 for never."""
    t = np.full((r_max + 1, r_max + 1), -1, dtype=np.int64)
    for r in range(1, r_max + 1):
        for f in range(1, r + 1):
            n = required_passes(f, r, method, alpha, prior=prior)
            t[f, r] = -1 if n is None else n
    return t


def mix_mc(rng, m, method, alpha=ALPHA, prior=None, p_after=None):
    """Monte Carlo over the suite mix: draw p and r, the window's failures, and the post-merge runs.
    p_after: function of p giving the post-merge rate (None: unchanged fix). Returns the share confirmed,
    the share never decidable, mean passes required, and the share of unchanged fixes whose error does not
    return within FOLLOW later runs."""
    p, r = draw_mix(rng, m)
    f = 1 + rng.binomial(r - 1, p)
    tab = n_table(MIX_R[1], method, alpha, prior)
    n = tab[f, r]
    pa = p if p_after is None else p_after(p)
    ok = n >= 0
    # first recurrence after the merge: geometric number of runs until the error returns (inf if pa == 0)
    first = np.where(pa > 0, rng.geometric(np.clip(pa, 1e-12, 1)), np.iinfo(np.int64).max)
    confirmed = ok & (first > n)
    return {"confirm": float(confirmed.mean()), "never": float((~ok).mean()),
            "mean_passes": float(n[ok].mean()) if ok.any() else None,
            "median_passes": float(np.median(n[ok])) if ok.any() else None,
            "quiet_follow": float((first > FOLLOW).mean()),
            "draws": int(m), "confirm_ci95": dict(zip(("lo", "hi"), wilson(int(confirmed.sum()), m)))}


# ---------------- rounds ----------------
def round1(rng):
    """How far does the paper's plug-in rule depart from its nominal 5% for a fix that changed nothing?"""
    grid = {}
    for p in P_GRID:
        for r in R_GRID:
            e = false_confirm_exact(p, r, "plugin")
            grid[f"pm{round(p * 1000)}_r{r}"] = {"exact": e["false_confirm"], "mean_passes": e["mean_passes"]}
    # Monte Carlo check of the exact values in four cells
    m = int(200000 * SCALE)
    mc = {}
    for p, r in [(0.01, 10), (0.05, 5), (0.1, 30), (0.2, 100)]:
        f = 1 + rng.binomial(r - 1, p, m)
        n = np.array([required_passes(int(k), r, "plugin") for k in range(1, r + 1)])[f - 1]
        first = rng.geometric(p, m)
        k = int((first > n).sum())
        lo, hi = wilson(k, m)
        mc[f"pm{round(p * 1000)}_r{r}"] = {"mc": k / m, "lo": lo, "hi": hi, "exact": grid[f"pm{round(p * 1000)}_r{r}"]["exact"]}
    mix = mix_mc(rng, int(400000 * SCALE), "plugin")
    # the true-rate rule (p known) for reference: exactly <= alpha by construction
    known = {f"pm{round(p * 1000)}": (1 - p) ** passes_for_rate(p) for p in P_GRID}
    worst = max(grid.values(), key=lambda v: v["exact"])
    return {"grid": grid, "mc_check": mc, "mix": mix, "known_rate": known, "draws_mc": m,
            "worst_cell": worst["exact"],
            "cells_over_10pct": int(sum(v["exact"] > 0.10 for v in grid.values())),
            "cells": len(grid)}


METHODS2 = [("plugin", None), ("cautious", None), ("beta", None), ("drop_first", None), ("eb", (1.0, 1.0))]


def _mname(m, prior):
    return "drop_first_uniform" if m == "eb" and prior == (1.0, 1.0) else m


def round2(rng):
    """Do the paper's cautious variants, or dropping the first failing run, hold the 5% bound, and at what
    cost in passes and undecidable fixes?"""
    out = {"grid": {}, "mix": {}, "mix_partial": {}, "worst_cell": {}}
    m = int(400000 * SCALE)
    for meth, prior in METHODS2:
        name = _mname(meth, prior)
        g = {}
        for p in P_GRID:
            for r in R_GRID:
                e = false_confirm_exact(p, r, meth, prior=prior)
                g[f"pm{round(p * 1000)}_r{r}"] = {"exact": e["false_confirm"], "never": e["never_confirms"],
                                     "mean_passes": e["mean_passes"]}
        out["grid"][name] = g
        out["worst_cell"][name] = max(v["exact"] for v in g.values())
        out["mix"][name] = mix_mc(rng, m, meth, prior=prior)
        out["mix_partial"][name] = mix_mc(rng, m, meth, prior=prior, p_after=lambda p: p / 2)
        out["mix_working"] = out.get("mix_working", {})
        out["mix_working"][name] = mix_mc(rng, m, meth, prior=prior, p_after=lambda p: 0.0 * p)
    # no finite rule can bound an unchanged fix's confirmation for every p: with f = 1 and r runs, the chance
    # that a fix with rate p is confirmed tends to 1 as p tends to 0 for any finite n; show it for drop_first_uniform
    out["tiny_p"] = {f"pm{round(p * 1000)}": false_confirm_exact(p, 30, "eb", prior=(1.0, 1.0))["false_confirm"]
                     for p in (0.001, 0.003)}
    out["draws"] = m
    return out


SUITE_TESTS = 1000     # intermittent tests in a simulated suite
HISTORY = 200          # history runs per test used to fit the prior
SUITES = 20            # independent suites in round 3
_LG = np.frompyfunc(math.lgamma, 1, 1)


def lg(x):
    return np.asarray(_LG(np.asarray(x, dtype=float)), dtype=float)


def fit_prior(counts, runs, grid=61):
    """Fit Beta(a, b) to per-test failure counts over `runs` history runs by maximum likelihood of a zero-truncated
    beta-binomial, using only tests that failed at least once (a test that never failed cannot be told apart from
    one that cannot fail). Grid search on log a in [-3, 3] and log b in [-1, 8], then a finer grid around the best."""
    k = np.asarray(counts, dtype=np.int64)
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


def draw_mix_sized(rng, m):
    """Fixes reach the queue in proportion to how often their test fails: p drawn from the mix weighted by p."""
    p, r = draw_mix(rng, 8 * m)
    keep = rng.random(8 * m) < p / MIX_P[1]
    p, r = p[keep][:m], r[keep][:m]
    if p.size < m:
        raise RuntimeError("size-biased draw came up short")
    return p, r


def mix_mc_p(rng, p, r, method, prior=None, p_after=None):
    """As mix_mc, for given p and r."""
    m = p.size
    f = 1 + rng.binomial(r - 1, p)
    tab = n_table(MIX_R[1], method, ALPHA, prior)
    n = tab[f, r]
    pa = p if p_after is None else p_after(p)
    ok = n >= 0
    first = np.where(pa > 0, rng.geometric(np.clip(pa, 1e-12, 1)), np.iinfo(np.int64).max)
    confirmed = ok & (first > n)
    return {"confirm": float(confirmed.mean()), "never": float((~ok).mean()),
            "median_passes": float(np.median(n[ok])) if ok.any() else None,
            "draws": int(m), "confirm_ci95": dict(zip(("lo", "hi"), wilson(int(confirmed.sum()), m)))}


def round3(rng):
    """Does the rule hold its bound when the prior comes from the suite's own failure history?"""
    m = int(400000 * SCALE)
    per = int(20000 * SCALE)
    suites = []
    for s in range(SUITES):
        ps = np.exp(rng.uniform(math.log(MIX_P[0]), math.log(MIX_P[1]), SUITE_TESTS))
        k = rng.binomial(HISTORY, ps)
        a, b = fit_prior(k, HISTORY)
        p, r = draw_mix(rng, per)
        res = mix_mc_p(rng, p, r, "eb", prior=(a, b))
        suites.append({"a": a, "b": b, "confirm": res["confirm"], "median_passes": res["median_passes"],
                       "never": res["never"], "failed_in_history": int((k >= 1).sum())})
    a0, b0 = suites[0]["a"], suites[0]["b"]
    out = {"suites": SUITES, "per_suite_draws": per, "draws": m,
           "suite_confirm_min": min(x["confirm"] for x in suites),
           "suite_confirm_max": max(x["confirm"] for x in suites),
           "suite_confirm_mean": float(np.mean([x["confirm"] for x in suites])),
           "suite_median_passes_min": min(x["median_passes"] for x in suites),
           "suite_median_passes_max": max(x["median_passes"] for x in suites),
           "suite_never_min": min(x["never"] for x in suites),
           "suite_never_max": max(x["never"] for x in suites),
           "prior_a": a0, "prior_b": b0, "prior_mean": a0 / (a0 + b0),
           "failed_in_history": suites[0]["failed_in_history"]}
    for label, draw in (("mix", draw_mix), ("sized", draw_mix_sized)):
        o = {}
        for meth, prior in (("plugin", None), ("beta", None), ("eb", (a0, b0))):
            p, r = draw(rng, m)
            o[meth] = mix_mc_p(rng, p, r, meth, prior=prior)
            p, r = draw(rng, m)
            o[meth]["partial_confirm"] = mix_mc_p(rng, p, r, meth, prior=prior, p_after=lambda q: q / 2)["confirm"]
        out[label] = o
    # worked examples from the paper's windows (no random draws): passes each rule asks for
    out["examples"] = {}
    for key, f_, r_ in (("s3_1of29", 1, 29), ("backup_2of13", 2, 13)):
        out["examples"][key] = {m: required_passes(f_, r_, m, prior=(a0, b0) if m == "eb" else None)
                                for m in ("plugin", "beta", "eb")}
    return out


BURST_IN = 0.02      # chance per run that a quiet test enters a burst
BURST_OUT = 0.2      # chance per run that a burst ends (mean burst of five runs)
BURST_P = 0.5        # failure rate during a burst
WAIT_CAP = 3000      # runs to wait for the error's first failure after the history
POST_CAP = 3000      # runs followed after the merge


def simulate_chain(rng, m, bursty):
    """Per fix: quiet failure rate from the mix and window length r from the mix; with bursty=True the test also
    enters bursts in which it fails at BURST_P. Each fix runs through four phases on its own clock: HISTORY runs
    (failures counted), waiting for the error's first failure (at most WAIT_CAP runs), the window of r runs from
    and including that failure, and up to POST_CAP runs after the merge. Returns history failures, f, r, whether
    the error appeared, and the index of the first post-merge run that failed (POST_CAP + 1 when none)."""
    pq, r = draw_mix(rng, m)
    st = rng.random(m) < BURST_IN / (BURST_IN + BURST_OUT) if bursty else np.zeros(m, dtype=bool)
    hist = np.zeros(m, dtype=np.int64)
    phase = np.zeros(m, dtype=np.int64)   # 0 history, 1 waiting, 2 window, 3 post, 4 done
    clock = np.zeros(m, dtype=np.int64)   # runs spent in the current phase
    f = np.zeros(m, dtype=np.int64)
    rc = np.zeros(m, dtype=np.int64)
    first = np.full(m, POST_CAP + 1, dtype=np.int64)
    seen = np.zeros(m, dtype=bool)
    for _ in range(HISTORY + WAIT_CAP + MIX_R[1] + POST_CAP + 5):
        if bursty:
            u = rng.random(m)
            st = np.where(st, u >= BURST_OUT, u < BURST_IN)
        fail = rng.random(m) < np.where(st, BURST_P, pq)
        clock += 1
        p0 = phase == 0
        hist += fail & p0
        go = p0 & (clock >= HISTORY)
        phase[go], clock[go] = 1, 0
        p1 = (phase == 1) & ~go
        start = p1 & fail
        seen |= start
        phase[start], clock[start], f[start], rc[start] = 2, 0, 1, 1
        giveup = p1 & ~fail & (clock >= WAIT_CAP)
        phase[giveup] = 4
        p2 = (phase == 2) & ~start
        f += fail & p2
        rc += p2
        merged = (phase == 2) & (rc >= r)
        phase[merged], clock[merged] = 3, 0
        p3 = (phase == 3) & ~merged
        rec = p3 & fail
        first[rec] = clock[rec]
        end = rec | (p3 & (clock >= POST_CAP))
        phase[end] = 4
        if (phase == 4).all():
            break
    return hist, f, r, seen, first


def round4(rng):
    """Do the rules hold when failures come in bursts?"""
    m = int(50000 * SCALE)
    out = {"draws": m}
    for label, bursty in (("independent", False), ("bursty", True)):
        hist, f, r, seen, first = simulate_chain(rng, m, bursty)
        prior = fit_prior(hist[:SUITE_TESTS], HISTORY)
        o = {"seen": float(seen.mean()), "prior_a": prior[0], "prior_b": prior[1],
             "window_rate_mean": float((f[seen] / r[seen]).mean())}
        fs, rs, fr = f[seen], r[seen], first[seen]
        n_hist = np.array([passes_for_rate((h + 1) / (HISTORY + 2)) for h in hist[seen]])
        for meth, pr in (("plugin", None), ("beta", None), ("eb", prior), ("history", None)):
            if meth == "history":
                n = n_hist
            else:
                n = n_table(MIX_R[1], meth, ALPHA, pr)[fs, rs]
            ok = (n >= 0) & (n <= POST_CAP)
            conf = ok & (fr > n)
            k = int(conf.sum())
            lo, hi = wilson(k, fs.size)
            o[meth] = {"confirm": k / fs.size, "lo": lo, "hi": hi,
                       "median_passes": float(np.median(n[n >= 0])), "undecided": float((~ok).mean())}
        o["n"] = int(fs.size)
        out[label] = o
    return out


ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def design():
    return {"alpha": ALPHA, "min_passes": MIN_PASSES, "mix_p_lo": MIX_P[0], "mix_p_hi": MIX_P[1],
            "mix_r_lo": MIX_R[0], "mix_r_hi": MIX_R[1], "follow": FOLLOW, "browser_scale": 0.25,
            "suite_tests": SUITE_TESTS, "history": HISTORY, "suites": SUITES, "burst_in": BURST_IN,
            "burst_out": BURST_OUT, "burst_len": 1 / BURST_OUT, "burst_p": BURST_P, "wait_cap": WAIT_CAP,
            "post_cap": POST_CAP, "beta_cap": 100000, "half": 0.5,
            "p_grid_min": min(P_GRID), "p_grid_max": max(P_GRID), "r_grid_min": min(R_GRID), "r_grid_max": max(R_GRID),
            "grid_cells": len(P_GRID) * len(R_GRID), "tiny_r": 30, "tiny_p1": 0.001, "tiny_p3": 0.003,
            "s3_f": 1, "s3_r": 29, "backup_f": 2, "backup_r": 13}


def _own_sha():
    """sha256 of this file, so the article can show which code produced its numbers (None in a browser)."""
    try:
        import hashlib
        with open(__file__, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except Exception:
        return None


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {"design": design()}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = _clean(r)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
