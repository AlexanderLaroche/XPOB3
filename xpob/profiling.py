"""
Per-stage timers for the fitter (off by default; no cost when off).

    from xpob import profiling
    profiling.enable(device="cuda")
    ... fit ...
    print(profiling.report())

Stages are marked in the code with `with profiling.stage("name"):`. On CUDA each stage records a pair of
events on the current stream (no synchronisation while fitting); flush() (call it after a host sync, e.g.
once per batch) folds completed events into the totals so a long run keeps no events alive, and report()
synchronises once and sums the elapsed times per name. On CPU it uses wall-clock time. Stages may nest; each is timed on its own, so nested
times are also counted in their parents. tests/bench_fit.py prints the table.
"""

import time
from collections import defaultdict
from contextlib import contextmanager

import torch

_on = False
_cuda = False                             # time with CUDA events (the fit runs on a GPU)
_events = []                              # (name, start, end): CUDA events or perf_counter floats
_tot = defaultdict(lambda: [0.0, 0])      # {name: [seconds, calls]} of the flushed events


def enable(on=True, device="cpu"):
    """Turn the timers on (or off). device: where the fit runs; CUDA events on a CUDA device, else wall
    clock."""
    global _on, _cuda
    _on = on
    _cuda = str(device).startswith("cuda")
    _events.clear()
    _tot.clear()


@contextmanager
def stage(name):
    if not _on:
        yield
        return
    if _cuda:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        yield
        b.record()
        _events.append((name, a, b))
    else:
        t0 = time.perf_counter()
        yield
        _events.append((name, t0, time.perf_counter()))


def flush(sync=False):
    """Fold the recorded events into the totals (all of them after a synchronisation; without one, those
    whose end event has completed, the rest stay pending)."""
    if sync and any(not isinstance(a, float) for _, a, _ in _events):
        torch.cuda.synchronize()
    pending = []
    for ev in _events:
        name, a, b = ev
        if isinstance(a, float):
            dt = b - a
        elif b.query():
            dt = a.elapsed_time(b) / 1e3
        else:
            pending.append(ev)
            continue
        _tot[name][0] += dt
        _tot[name][1] += 1
    _events[:] = pending


def totals():
    """{name: (seconds, calls)} over the recorded stages."""
    flush(sync=True)
    return {k: tuple(v) for k, v in _tot.items()}


def report(n_stars=None, wall=None):
    """A table of the stage totals, slowest first (per star if n_stars is given)."""
    tot = totals()
    lines = [f"{'stage':28s} {'calls':>7s} {'total s':>9s}" + (f" {'ms/star':>9s}" if n_stars else "")
             + (f" {'% wall':>7s}" if wall else "")]
    for name, (s, n) in sorted(tot.items(), key=lambda kv: -kv[1][0]):
        lines.append(f"{name:28s} {n:7d} {s:9.3f}" + (f" {1e3 * s / n_stars:9.3f}" if n_stars else "")
                     + (f" {100 * s / wall:6.1f}%" if wall else ""))
    return "\n".join(lines)
