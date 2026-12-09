"""
Benchmark of the fitter on synthetic stars with a production-size grid (no data files). GPU by default.

    python tests/bench_fit.py                                  # M = 2000 templates, 1024 stars, batch 128
    python tests/bench_fit.py --M 2000 --n 2048 --batch 256 --models ms,msms
    python tests/bench_fit.py --trace trace.json               # + a torch.profiler trace (chrome://tracing)
    python tests/bench_fit.py --fit-args "--fused-screen 1 --fused-refine 1"   # the fused kernels (#2)

Prints stars/s and the per-stage table of xpob.profiling (stages marked in xpob/fit.py, screen.py,
refine.py; nested stages are also counted in their parents: model.* > screen / refine.* > pairs.*,
refine.f32 / refine.polish64). The first batch is a warm-up (CUDA context, the kernel build, cuBLAS
handles) and is not timed.

On real stars, the same table comes from the fit itself:

    python -m xpob.fit --release r31 --limit 2048 --profile --out runs/bench/fit.fits

For a kernel-level timeline use Nsight Systems:

    nsys profile -t cuda,nvtx -o bench python tests/bench_fit.py --n 512

Record the GPU (nvidia-smi), torch and CUDA versions with every number.
"""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_regression import E_FOLD, apply_fit_args, fit_observed, problem, to_host   # noqa: E402  (also on main)
from xpob.distance import lnk_moments                            # noqa: E402
from xpob.fit import FitConfig, Grids, MODELS                    # noqa: E402
try:
    from xpob import profiling                                   # noqa: E402
except ImportError:                                              # main (1.2.0): stars/s only
    profiling = None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--M", type=int, default=2000, help="templates in the synthetic grid")
    ap.add_argument("--n", type=int, default=1024, help="stars timed (after one warm-up batch)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--e-fold", type=int, default=E_FOLD, help="extinction starts per batched call (0 = all)")
    ap.add_argument("--fit-args", default="", help="FitConfig overrides, e.g. '--fused-screen 1 --fused-refine 1'")
    ap.add_argument("--trace", default=None, help="write a torch.profiler chrome trace here")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    models = tuple(m for m in MODELS if m in a.models.split(","))

    (flux, A, F, counts, labels), stars = problem(M=a.M, N=a.n + a.batch, seed=11)
    G = Grids(flux, A, a.device, F, counts)
    G.ms_lab = tuple(torch.as_tensor(labels[k], device=a.device, dtype=torch.float64) for k in ("bp_rp", "mg"))
    cfg = apply_fit_args(replace(FitConfig(), pick_temper=True), a.fit_args)
    fl, cov, plx, eplx, E_map, sigE = stars
    m_u, s_u = lnk_moments(plx, eplx, cfg.distance_L_kpc)
    dev = dict(device=a.device, dtype=torch.float64)
    cols = [torch.as_tensor(v, **dev) for v in (fl, cov, plx, E_map, m_u, s_u, sigE)]

    def batch(b0):
        b = slice(b0, b0 + a.batch)
        return to_host(fit_observed(*(c[b] for c in cols), G, cfg, models, e_fold=a.e_fold))

    batch(0)                                                     # warm-up
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()
    if profiling:
        profiling.enable(device=a.device)
    prof = None
    if a.trace:
        acts = [torch.profiler.ProfilerActivity.CPU] + (
            [torch.profiler.ProfilerActivity.CUDA] if a.device.startswith("cuda") else [])
        prof = torch.profiler.profile(activities=acts)
        prof.__enter__()
    t0 = time.perf_counter()
    for b0 in range(a.batch, a.batch + a.n, a.batch):
        batch(b0)
        if profiling:
            profiling.flush()
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    if prof is not None:
        prof.__exit__(None, None, None)
        prof.export_chrome_trace(a.trace)
        print(prof.key_averages().table(sort_by="self_cuda_time_total" if a.device.startswith("cuda")
                                        else "self_cpu_time_total", row_limit=25))
    name = torch.cuda.get_device_name() if a.device.startswith("cuda") else "cpu"
    print(f"{a.n} stars, M = {a.M}, batch {a.batch}, e_fold {a.e_fold}, {a.fit_args or 'default config'}, models {','.join(models)}, {name}, torch {torch.__version__}")
    print(f"wall {wall:.2f} s = {1e3 * wall / a.n:.2f} ms/star = {a.n / wall:.1f} stars/s")
    if profiling:
        print(profiling.report(a.n, wall))


if __name__ == "__main__":
    main()
