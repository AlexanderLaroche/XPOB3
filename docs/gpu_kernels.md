# GPU kernels and other architectures

The fitter's CUDA code is in `xpob/kernels.py`: one source, built with `nvcc` for the
`sm_{major}{minor}` of the device it runs on (flags `kernels.NVCC_FLAGS`) and cached in `xpob/_build/`.
It is written in plain CUDA C so that it builds on the production Pascal GPU (sm_61), where Triton and
`torch.compile` are not available. Nothing in it is Pascal-only. `python tests/check_kernels_build.py 61 80 90`
compiles every kernel for those architectures without a GPU and prints each kernel's registers and
shared memory.

| kernel | used by | option | per block |
|---|---|---|---|
| `pair_kernel` | element-wise stage of `screen.screen_pairs` (Gram matrices from cuBLAS) | default | 32 x 8 pairs |
| `pair_fused_kernel` | `screen.screen_pairs_fused`: dot products, solve, threshold compaction, tile statistics; no M x M arrays | `--fused-screen 1` | 32 x 32 pairs |
| `refine_kernel` | `refine.refine`'s float32 template-covariance pass, the whole Gauss-Newton loop | `--fused-refine 1` | one candidate |

The fused paths are opt-in in `FitConfig` (`fused_screen`, `fused_refine`; the fit header records the code
that ran: `PAIRSCR` = `cuda-kernel-fused` / `torch-fused`, `REFINE32` = `cuda-fused` / `torch`). Release `r34`
turns both on, and the Paper I fit (r3.4, fitter 1.3.1) ran with them. They stay off by default until `tests/test_kernels.py`, `tests/bench_fit.py` and the acceptance check
of #2 have run on the GPU. Each has a PyTorch reference that is tested on CPU: `screen._fused_pass_torch`
(the same pass, so `screen_pairs_fused` runs end to end on CPU) and `refine._refine_block`.

## Compile-time constants to retune per architecture

| constant | value | meaning | sm_61 (Pascal) | sm_80 / sm_90 (A100 / H100) |
|---|---|---|---|---|
| `FT` | 32 | fused pair screen tile (`screen.TILE` is read from it: one source) | 33 KB shared memory per block: 2 blocks / SM | 164 / 228 KB per SM: 4-6 blocks; try `FT` 64 with 4 rows per thread |
| `FLMAX` | 64 | max pixels L in shared memory | L = 60 | same |
| `RT` | 256 | refine threads per block (`__launch_bounds__(RT, 2)`: <= 128 registers) | 2 blocks / SM | raise the min-blocks bound to 3-4 (65536 registers per SM on both) |
| `RL`, `RP` | 64, 4 | refine max L and parameters | | |
| `screen.FUSED_CAP` | 4096 | per-star buffer of the fused screen (>= 2 k) | 128 stars x 4096 x 12 B = 6 MB | same |

## Tuning not done yet (needs a GPU to measure)

* `pair_fused_kernel`: each thread computes 4 i x 1 j pairs, so per pixel it issues 10 shared loads for
  16 FMAs and is likely limited by shared-memory loads on sm_61. Blocking 4 i x 4 j per thread (64x64
  tiles, or 64 threads per 32x32 tile) with l-major tiles and float4 loads gives 16 loads per 64 FMAs
  (est. 1.5-2x on the screen pass).
* `refine_kernel`: one 256-thread block per candidate does a right-looking Cholesky with 2 block
  barriers per column (~128 per evaluation) for little arithmetic, and warps P+1..7 idle during the
  triangular solve. One candidate per warp (or 2-4 per block) with a register / shuffle Cholesky, and a
  column-oriented forward substitution (no reduction per row), should cut an evaluation's time by ~2x.
* Launch the fused screen's retry passes over the active stars only (now every star's blocks launch and
  inactive ones return at once) and over the upper-triangle tiles only (half the grid returns at once).

## What changes on A100 / H100

* **float64 at 1/2 of the float32 rate** (Pascal: 1/32). The float64 refinement polish, the whiteners
  and the screens' float64 set-up become nearly free, and the float32 pass of `refine` could run in
  float64 (no trust region needed) at little cost. Re-time with `bench_fit.py` before moving work around.
* **Tensor cores.** The pair screen's dot products (`T_i . T_j` etc., L = 60) are small GEMM tiles. With
  `mma.sync` (TF32, or 3xTF32 for float32-equivalent accuracy) inside `pair_fused_kernel`, or
  `torch.backends.cuda.matmul.allow_tf32` for the unfused path's Gram matrices (the fitter sets it to
  False: the screen's 3x3 solves are ill-conditioned for near-twins, so check S against float32 first).
* **Triton / `torch.compile`** become available: a Triton port of `refine_kernel` would be easier to
  maintain and to tune than the CUDA C.
* **Larger shared memory** (up to 227 KB per block with the opt-in attribute): bigger pair tiles and the
  per-candidate C, F_1, F_2 of `refine_kernel` in shared memory instead of registers.
* **CUDA Graphs** (`torch.cuda.graphs`): with the fused kernels, a batch is a short, fixed sequence of
  launches; capturing it removes the remaining launch overhead. The fused screen's retry loop has one
  host synchronisation per pass, which a graph cannot contain: capture the first pass and fall back
  outside the graph for the rare retries (a retry only runs the tiles whose minimum S is at or below the
  new threshold, a small fraction of the grid).
* **Multi-GPU**: `pipeline/run_catalogue.sh` with `GPUS=0,1,...` and `JOBS_PER_GPU` (MPS recommended).

## Checking a build on a new GPU

```bash
python tests/check_kernels_build.py 80 90         # compiles, registers, shared memory (no GPU needed)
python tests/test_kernels.py                      # kernels vs PyTorch references, + screen timing at M = 2000
python tests/bench_fit.py --n 2048 --fit-args "--fused-screen 1 --fused-refine 1"
```
