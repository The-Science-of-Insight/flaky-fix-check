"""Benchmark case for fix_confirm: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import flaky_fix_check as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    window = [1] + list((rng.random(n) < 0.1).astype(int))
    after = list((rng.random(n) < 0.02).astype(int))
    return lambda: tool.confirm(window, after, method="plugin")
