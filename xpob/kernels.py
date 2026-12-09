"""
Fused CUDA kernel for the pair screen's element-wise stage.

screen.screen_pairs evaluates, for every star and template pair, a 3x3 solve,
the full objective S, the linear evidence and the admissibility cuts. In
PyTorch that is ~30 separate passes over (stars, M, M) arrays, which
dominates the run time with a ~2000-template MS grid (2M MS+MS pairs per
star). This kernel does it in one pass per pair and skips the j < i half
(each unordered pair once). The arithmetic mirrors screen._pair_elementwise_torch and its solve,
screen._pair_solve (which also recomputes the amplitudes of the pairs kept), line by line in float32;
tests/test_kernels.py checks they agree.

Built with nvcc into a small shared library on first use (cached in
xpob/_build/, keyed by the source hash) and called through ctypes with raw
device pointers: torch.compile/Triton do not support this Pascal GPU (sm_61),
Numba's CUDA driver crashes in this environment, and torch's inline extension
builder needs ninja, which is not installed.
"""

import ctypes
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import torch


_SRC = r"""
#include <cuda_runtime.h>
#include <math.h>

/* The screen's arithmetic for one pair (i, j >= i) of one star, from its 4 dot products, the templates'
   statistics and the star's priors: the 3x3 solve, clamps, S and lnz with the admissibility cuts
   (S = inf: not admissible; lnz = -inf: left out of the evidence sums). screen._pair_elementwise_torch
   and screen._pair_solve are the same, line by line. */
__device__ __forceinline__ void pair_score(
    float gtt, float gtu, float g_ut, float guu,
    float tti, float tui, float uui, float tyi, float uyi, float ttj, float tuj, float uuj, float tyj, float uyj,
    float q11, float q12, float q22, float ivc, float k, float lndet, float sumq, float tsi, float tsj,
    float secmin, float amax, float cmax, float rdmin, float* S, float* LNZ)
{
    float h11 = (tti + q11) * k;
    float h22 = (ttj + q22) * k;
    float h12 = (gtt + q12) * k;
    float h13 = (tui + gtu) * k;
    float h23 = (g_ut + tuj) * k;
    float h33 = (uui + 2.f * guu + uuj + ivc) * k;
    float b1 = tyi + (q11 + q12);
    float b2 = tyj + (q12 + q22);
    float b3 = uyi + uyj;

    float c11 = h22 * h33 - h23 * h23, c12 = h13 * h23 - h12 * h33, c13 = h12 * h23 - h13 * h22;
    float c22 = h11 * h33 - h13 * h13, c23 = h12 * h13 - h11 * h23, c33 = h11 * h22 - h12 * h12;
    float det = h11 * c11 + h12 * c12 + h13 * c13;
    float bk1 = b1 * k, bk2 = b2 * k, bk3 = b3 * k;
    float a1 = (c11 * bk1 + c12 * bk2 + c13 * bk3) / det;
    float a2 = (c12 * bk1 + c22 * bk2 + c23 * bk3) / det;
    float c  = (c13 * bk1 + c23 * bk2 + c33 * bk3) / det;
    a1 = fminf(fmaxf(a1, 0.f), amax);        /* NaN -> 0, as torch.clamp would not; */
    a2 = fminf(fmaxf(a2, 0.f), amax);        /* such entries are rejected below     */
    c  = fminf(fmaxf(c, -cmax), cmax);

    float quad = h11 * a1 * a1 + h22 * a2 * a2 + h33 * c * c
               + 2.f * (h12 * a1 * a2 + h13 * a1 * c + h23 * a2 * c);
    float s = quad / k - 2.f * (b1 * a1 + b2 * a2 + b3 * c) + sumq;
    float l1 = a1 * tsi, l2 = a2 * tsj;
    float frac = fminf(l1, l2) / (l1 + l2);

    bool ok_det = isfinite(det) && det > 0.f;
    bool bad = !(isfinite(s) && frac >= secmin && ok_det);
    bool trusted = ok_det && det / (h11 * h22 * h33) >= rdmin;
    *S = bad ? INFINITY : s;
    *LNZ = (bad || !trusted) ? -INFINITY
         : -0.5f * s - 0.5f * (logf(det) - 3.f * logf(k)) + 0.5f * lndet;
}

#define PAIR_ARGS(n, i, j) \
    tt[(n) * M + (i)], tu[(n) * M + (i)], uu[(n) * M + (i)], ty[(n) * M + (i)], uy[(n) * M + (i)], \
    tt[(n) * M + (j)], tu[(n) * M + (j)], uu[(n) * M + (j)], ty[(n) * M + (j)], uy[(n) * M + (j)], \
    q11[n], q12[n], q22[n], ivc[n], kp[n], lndet[n], sumq[n], tsum[i], tsum[j], secmin, amax, cmax, rdmin

__global__ void pair_kernel(
    const float* gtt, const float* gtu, const float* guu,
    const float* tt, const float* tu, const float* uu, const float* ty, const float* uy,
    const float* q11, const float* q12, const float* q22, const float* ivc, const float* kp,
    const float* lndet, const float* sumq, const float* tsum,
    float secmin, float amax, float cmax, float rdmin, int M,
    float* S, float* LNZ)
{
    /* Block (32, 8): j = j0 + lx, i = i0 + ly. g_ut = gtu[n, j, i] is the transposed entry; read
       directly, a warp's 32 loads would be M floats apart (one 32-byte transaction each). Staged through
       shared memory instead: row j0 + r of the block's tile is 8 consecutive floats of gtu. */
    __shared__ float tile[32][9];
    int lx = threadIdx.x, ly = threadIdx.y;
    int j0 = blockIdx.x * 32, i0 = blockIdx.y * 8, n = blockIdx.z;
    int j = j0 + lx, i = i0 + ly;
    if (j0 + 31 >= i0) {                       /* the block touches j >= i: stage the transposed tile */
        int t = ly * 32 + lx, r = t >> 3, cidx = t & 7;
        if (j0 + r < M && i0 + cidx < M)
            tile[r][cidx] = gtu[((long)n * M + j0 + r) * M + i0 + cidx];
    }
    __syncthreads();
    if (i >= M || j >= M) return;
    long o = ((long)n * M + i) * M + j;
    if (j < i) {                               /* each unordered pair once */
        S[o] = INFINITY; LNZ[o] = -INFINITY;
        return;
    }
    pair_score(gtt[o], gtu[o], tile[lx][ly], guu[o], PAIR_ARGS(n, i, j), &S[o], &LNZ[o]);
}

#ifndef __CUDACC_RTC__                         /* host launcher: nvcc only (NVRTC: tests/check_kernels_build.py) */
extern "C" int pair_screen(
    const float* gtt, const float* gtu, const float* guu,
    const float* tt, const float* tu, const float* uu, const float* ty, const float* uy,
    const float* q11, const float* q12, const float* q22, const float* ivc, const float* kp,
    const float* lndet, const float* sumq, const float* tsum,
    float secmin, float amax, float cmax, float rdmin, int nn, int M,
    float* S, float* LNZ, void* stream)
{
    dim3 block(32, 8);
    dim3 grid((M + 31) / 32, (M + 7) / 8, nn);
    pair_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(gtt, gtu, guu, tt, tu, uu, ty, uy,
        q11, q12, q22, ivc, kp, lndet, sumq, tsum,
        secmin, amax, cmax, rdmin, M, S, LNZ);
    return (int)cudaGetLastError();
}
#endif

/* ---- fused pair screen (screen.screen_pairs_fused): no M x M arrays ----
   Block (32, 8) per tile of FT x FT pairs (ib, jb >= ib) of star n. The tile's rows of T and U (FT
   templates i, FT templates j, L <= FLMAX) are staged in shared memory, padded to FLMAX + 1 floats so
   that the 32 lanes of a warp (32 templates j) read 32 different banks. Thread (lx, ly) evaluates the
   pairs (ib FT + ly + 8 r, jb FT + lx), r = 0..3: 16 dot products accumulated with fmaf. Each admissible
   pair with S <= tau[n] is appended to the star's buffer (atomic counter; written while below cap); the
   tile's min S and the (max, sum exp) of its lnz go to bmin / lm / ls[(n nb + ib) nb + jb]. On a retry
   (a later pass with another tau) only tiles whose min S is at or below tau run, and the tile statistics
   of the first pass are kept. FT and FLMAX
   are compile-time constants to retune per architecture (shared memory: 4 FT (FLMAX + 1) floats). */
#define FT 32
#define FLMAX 64

__device__ __forceinline__ void lse_merge(float& m, float& s, float m2, float s2)
{
    if (m2 == -INFINITY) return;
    if (m == -INFINITY) { m = m2; s = s2; return; }
    if (m2 > m) { s = s * expf(m - m2) + s2; m = m2; }
    else s += s2 * expf(m2 - m);
}

#define RC const float* __restrict__
__global__ void pair_fused_kernel(
    RC T, RC U, RC tt, RC tu, RC uu, RC ty, RC uy, RC q11, RC q12, RC q22, RC ivc, RC kp, RC lndet, RC sumq,
    RC tsum, RC tau, const int* __restrict__ active,
    float secmin, float amax, float cmax, float rdmin, int M, int L, int cap, int nb, int retry,
    int* __restrict__ cnt, float* __restrict__ bS, int* __restrict__ bI, float* __restrict__ bZ,
    float* __restrict__ bmin, float* __restrict__ lm, float* __restrict__ ls)
{
    __shared__ float Ti[FT][FLMAX + 1], Ui[FT][FLMAX + 1], Tj[FT][FLMAX + 1], Uj[FT][FLMAX + 1];
    __shared__ float wm[8], ws[8], wmin[8];
    int n = blockIdx.z, ib = blockIdx.y, jb = blockIdx.x;
    int lx = threadIdx.x, ly = threadIdx.y, tid = ly * 32 + lx;
    long blk = ((long)n * nb + ib) * nb + jb;
    if (!active[n]) return;
    if (retry) {                               /* only tiles with a pair at or below tau; stats are known */
        if (jb < ib || !(bmin[blk] <= tau[n])) return;
    } else if (jb < ib) {                      /* each unordered pair once */
        if (tid == 0) { bmin[blk] = INFINITY; lm[blk] = -INFINITY; ls[blk] = 0.f; }
        return;
    }
    const float* Tn = T + (long)n * M * L;
    const float* Un = U + (long)n * M * L;
    for (int t = tid; t < FT * L; t += 256) {
        int r = t / L, l = t - r * L, gi = ib * FT + r, gj = jb * FT + r;
        Ti[r][l] = gi < M ? Tn[(long)gi * L + l] : 0.f;
        Ui[r][l] = gi < M ? Un[(long)gi * L + l] : 0.f;
        Tj[r][l] = gj < M ? Tn[(long)gj * L + l] : 0.f;
        Uj[r][l] = gj < M ? Un[(long)gj * L + l] : 0.f;
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
    for (int l = 0; l < L; l++) {
        float tj = Tj[lx][l], uj = Uj[lx][l];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            float ti = Ti[ly + 8 * r][l], ui = Ui[ly + 8 * r][l];   /* the same for the whole warp */
            acc[r][0] = fmaf(ti, tj, acc[r][0]);
            acc[r][1] = fmaf(ti, uj, acc[r][1]);
            acc[r][2] = fmaf(tj, ui, acc[r][2]);
            acc[r][3] = fmaf(ui, uj, acc[r][3]);
        }
    }

    int j = jb * FT + lx;
    float tn = tau[n], m_run = -INFINITY, s_run = 0.f, mn = INFINITY;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int i = ib * FT + ly + 8 * r;
        if (i >= M || j >= M || j < i) continue;
        float sv, zv;
        pair_score(acc[r][0], acc[r][1], acc[r][2], acc[r][3], PAIR_ARGS(n, i, j), &sv, &zv);
        if (!retry) { mn = fminf(mn, sv); lse_merge(m_run, s_run, zv, 1.f); }
        if (sv <= tn && isfinite(sv)) {
            int p = atomicAdd(&cnt[n], 1);
            if (p < cap) {
                long o = (long)n * cap + p;
                bS[o] = sv; bI[o] = i * M + j; bZ[o] = zv;
            }
        }
    }
    if (retry) return;                         /* uniform over the block */
    for (int off = 16; off > 0; off >>= 1) {
        float m2 = __shfl_down_sync(0xffffffffu, m_run, off);
        float s2 = __shfl_down_sync(0xffffffffu, s_run, off);
        float n2 = __shfl_down_sync(0xffffffffu, mn, off);
        lse_merge(m_run, s_run, m2, s2);
        mn = fminf(mn, n2);
    }
    if (lx == 0) { wm[ly] = m_run; ws[ly] = s_run; wmin[ly] = mn; }
    __syncthreads();
    if (tid == 0) {
        float m = wm[0], s = ws[0], mm = wmin[0];
        for (int w = 1; w < 8; w++) { lse_merge(m, s, wm[w], ws[w]); mm = fminf(mm, wmin[w]); }
        bmin[blk] = mm; lm[blk] = m; ls[blk] = s;
    }
}

#ifndef __CUDACC_RTC__                         /* host launcher: nvcc only (NVRTC: tests/check_kernels_build.py) */
extern "C" int pair_fused(
    const float* T, const float* U,
    const float* tt, const float* tu, const float* uu, const float* ty, const float* uy,
    const float* q11, const float* q12, const float* q22, const float* ivc, const float* kp,
    const float* lndet, const float* sumq, const float* tsum, const float* tau, const int* active,
    float secmin, float amax, float cmax, float rdmin, int nn, int M, int L, int cap, int retry,
    int* cnt, float* bS, int* bI, float* bZ, float* bmin, float* lm, float* ls, void* stream)
{
    if (L > FLMAX) return -1;
    int nb = (M + FT - 1) / FT;
    dim3 block(32, 8);
    dim3 grid(nb, nb, nn);
    pair_fused_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(T, U, tt, tu, uu, ty, uy,
        q11, q12, q22, ivc, kp, lndet, sumq, tsum, tau, active, secmin, amax, cmax, rdmin, M, L, cap, nb,
        retry, cnt, bS, bI, bZ, bmin, lm, ls);
    return (int)cudaGetLastError();
}
#endif

/* ---- fused float32 refinement (refine._refine_block with per-candidate template covariances) ----
   One block of RT threads per (star n, candidate k) runs the whole Gauss-Newton loop of refine's float32
   pass: n_iter evaluations and steps, then a final evaluation. Per evaluation:
     model  c_i = t_i e^{-A dE} (e^u), s = sum a_i c_i, r = f - s, J = [c_1 (c_2) -A s (s)]
     C_k    = C + sum_i a_i^2 (c_i c_i^T) o F_i: each thread owns RE entries of the lower triangle and
              keeps their C, F_1, F_2 in registers, loaded once per candidate
     L_k    Cholesky in shared memory (right-looking, 2 barriers per column, one warp per row of the
            trailing update); on failure the factor of C
            (Lc0), and ldiff = NaN, as refine does
     [rw | Jw] = L_k^-1 [r | J]: one warp per right-hand side
     H = Jw^T Jw + Lam, g = Jw^T rw - Lam (theta - mu): 15 warp-reduced dot products
     step   P x P LU with partial pivoting (torch.linalg.solve_ex), dE/u capped at +-step_cap (NaN kept),
            a singular or non-finite step marks the candidate failed and is not taken; amplitudes >= 0
   Final: chi2, prior, phi (NaN if failed), lnZ = -phi/2 - ln|det H|/2 + ln|det Lam|/2 - ldiff/2. */
#define RL 64                                   /* max pixels L */
#define RP 4                                    /* max parameters: a1, (a2), dE, (u) */
#define RT 256                                  /* threads: 8 warps; warps 0..P solve one column of [r | J] each */
#define RE ((RL * (RL + 1) / 2 + RT - 1) / RT)  /* lower-triangle entries per thread */

__device__ void tri_index(int e, int* a, int* b)  /* e -> (a, b), a >= b, row-major lower triangle */
{
    int r = (int)((sqrtf(8.f * e + 1.f) - 1.f) * 0.5f);
    while (r * (r + 1) / 2 > e) r--;
    while ((r + 1) * (r + 2) / 2 <= e) r++;
    *a = r; *b = e - r * (r + 1) / 2;
}

/* Solve H x = g (P <= RP) in place by LU with partial pivoting; returns 1 if a pivot is exactly 0
   (torch.linalg.solve_ex info != 0). *logdet = ln |det H| (-inf when singular). */
__device__ int lu_solve(float (*H)[RP], float* g, int P, float* logdet)
{
    int info = 0;
    float ld = 0.f;
    for (int c = 0; c < P; c++) {
        int p = c;
        for (int r = c + 1; r < P; r++) if (fabsf(H[r][c]) > fabsf(H[p][c])) p = r;
        if (p != c) {
            for (int q = 0; q < P; q++) { float t = H[c][q]; H[c][q] = H[p][q]; H[p][q] = t; }
            float t = g[c]; g[c] = g[p]; g[p] = t;
        }
        float piv = H[c][c];
        if (piv == 0.f) { info = 1; ld = -INFINITY; continue; }
        ld += logf(fabsf(piv));
        for (int r = c + 1; r < P; r++) {
            float m = H[r][c] / piv;
            for (int q = c; q < P; q++) H[r][q] -= m * H[c][q];
            g[r] -= m * g[c];
        }
    }
    for (int c = P - 1; c >= 0; c--) {
        float x = g[c];
        for (int q = c + 1; q < P; q++) x -= H[c][q] * g[q];
        g[c] = x / H[c][c];
    }
    *logdet = ld;
    return info;
}

__device__ float warp_sum(float v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void __launch_bounds__(RT, 2) refine_kernel(
    const float* C, const float* Lc0, const float* f, const float* A,
    const float* t1, const float* t2, const float* F1, const long long* idx1,
    const float* F2, const long long* idx2, const float* Lam, const float* mu /* (N, P) */, const float* theta0,
    int K, int L, int P, int n_amp, int lnk, int n_iter, float step_cap,
    float* theta_out, float* chi2_out, float* prior_out, float* phi_out, float* lnz_out, float* step_out,
    unsigned char* failed_out)
{
    __shared__ float Lm[RL][RL + 1];            /* C_k, then its Cholesky factor (lower) */
    __shared__ float X[RP + 1][RL];             /* [r | J], then L_k^-1 [r | J] */
    __shared__ float c1s[RL], c2s[RL];
    __shared__ float th[RP], dots[16], ld_k;
    __shared__ float H[RP][RP], g[RP];          /* thread 0's P x P system (shared: fewer registers) */
    __shared__ int chol_bad;
    __shared__ float lndet0;

    int nk = blockIdx.x, n = nk / K;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int ntri = L * (L + 1) / 2;
    const float* Cn = C + (long)n * L * L;
    const float* F1k = F1 ? F1 + idx1[nk] * (long)L * L : 0;
    const float* F2k = F2 ? F2 + idx2[nk] * (long)L * L : 0;
    const float* t1k = t1 + (long)nk * L;
    const float* t2k = t2 ? t2 + (long)nk * L : 0;
    const float* fn = f + (long)n * L;
    const float* Lamn = Lam + (long)n * P * P;

    float cb[RE], f1r[RE], f2r[RE];
    #pragma unroll
    for (int q = 0; q < RE; q++) {
        int e = tid + q * RT, a = 0, b = 0;
        cb[q] = f1r[q] = f2r[q] = 0.f;
        if (e < ntri) {
            tri_index(e, &a, &b);
            cb[q] = Cn[a * L + b];
            if (F1k) f1r[q] = F1k[a * L + b];
            if (F2k) f2r[q] = F2k[a * L + b];
        }
    }
    if (tid < P) th[tid] = theta0[(long)nk * P + tid];
    if (warp == 0) {                            /* ln det of the factor of C, for ldiff */
        float v = 0.f;
        for (int a = lane; a < L; a += 32) v += logf(Lc0[(long)n * L * L + a * L + a]);
        v = warp_sum(v);
        if (lane == 0) lndet0 = v;
    }
    float logdet_lam = 0.f, last_step = 0.f;
    bool failed = false;
    if (tid == 0) {
        for (int p = 0; p < P; p++) { g[p] = 0.f; for (int q = 0; q < P; q++) H[p][q] = Lamn[p * P + q]; }
        lu_solve(H, g, P, &logdet_lam);
    }
    __syncthreads();

    for (int it = 0; it <= n_iter; it++) {
        bool final = it == n_iter;
        /* model, residual and Jacobian */
        for (int a = tid; a < L; a += RT) {
            float sc = expf(-A[a] * th[n_amp]);
            if (lnk) sc *= expf(th[P - 1]);
            float c1 = t1k[a] * sc, c2 = t2k ? t2k[a] * sc : 0.f;
            float sm = th[0] * c1 + (n_amp == 2 ? th[1] * c2 : 0.f);
            c1s[a] = c1; c2s[a] = c2;
            X[0][a] = fn[a] - sm;
            X[1][a] = c1;
            if (n_amp == 2) X[2][a] = c2;
            X[n_amp + 1][a] = -A[a] * sm;
            if (lnk) X[n_amp + 2][a] = sm;
        }
        if (tid == 0) chol_bad = 0;
        __syncthreads();
        /* C_k */
        float w1 = th[0] * th[0], w2 = n_amp == 2 ? th[1] * th[1] : 0.f;
        #pragma unroll
        for (int q = 0; q < RE; q++) {           /* (a, b) recomputed: kept in registers, they spill */
            int e = tid + q * RT, a, b;
            if (e < ntri) {
                tri_index(e, &a, &b);
                float v = cb[q];
                if (F1k) v += w1 * c1s[a] * c1s[b] * f1r[q];
                if (F2k) v += w2 * c2s[a] * c2s[b] * f2r[q];
                Lm[a][b] = v;
            }
        }
        __syncthreads();
        /* Cholesky */
        for (int j = 0; j < L; j++) {
            float d = Lm[j][j];
            if (tid == 0 && !(d > 0.f && isfinite(d))) chol_bad = 1;
            float sq = sqrtf(d), rsq = 1.f / sq;
            for (int i = j + 1 + tid; i < L; i += RT) Lm[i][j] *= rsq;
            __syncthreads();
            if (tid == 0) Lm[j][j] = sq;
            for (int a = j + 1 + warp; a < L; a += RT / 32)          /* trailing update, row a per warp */
                for (int b = j + 1 + lane; b <= a; b += 32)
                    Lm[a][b] -= Lm[a][j] * Lm[b][j];
            __syncthreads();
        }
        bool bad_chol = chol_bad;
        if (bad_chol) {                         /* fall back to the factor of C */
            for (int a = warp; a < L; a += RT / 32)
                for (int b = lane; b <= a; b += 32) Lm[a][b] = Lc0[(long)n * L * L + a * L + b];
            __syncthreads();
        }
        /* [rw | Jw] = L_k^-1 [r | J], one warp per column */
        if (warp <= P) {
            float* x = X[warp];
            for (int a = 0; a < L; a++) {
                float v = 0.f;
                for (int b = lane; b < a; b += 32) v += Lm[a][b] * x[b];
                v = warp_sum(v);
                if (lane == 0) x[a] = (x[a] - v) / Lm[a][a];
                __syncwarp();
            }
        }
        __syncthreads();
        /* dots: 0 chi2, 1..P Jw_p . rw, then Jw_p . Jw_q (p <= q) */
        for (int d = warp; d < 1 + P + P * (P + 1) / 2; d += RT / 32) {
            int u, v;
            if (d == 0) { u = 0; v = 0; }
            else if (d <= P) { u = d; v = 0; }
            else {
                int e = d - 1 - P, p = 0;
                while (e >= P - p) { e -= P - p; p++; }
                u = 1 + p; v = 1 + p + e;
            }
            float s = 0.f;
            for (int a = lane; a < L; a += 32) s += X[u][a] * X[v][a];
            s = warp_sum(s);
            if (lane == 0) dots[d] = s;
        }
        if (final && warp == RT / 32 - 1) {   /* ln det L_k, for ldiff */
            float v = 0.f;
            for (int a = lane; a < L; a += 32) v += logf(Lm[a][a]);
            v = warp_sum(v);
            if (lane == 0) ld_k = v;
        }
        __syncthreads();
        if (tid == 0) {
            float dd[RP], prior = 0.f;
            for (int p = 0; p < P; p++) dd[p] = th[p] - mu[(long)n * P + p];
            int e = 1 + P;
            for (int p = 0; p < P; p++)
                for (int q = p; q < P; q++) { H[p][q] = H[q][p] = dots[e]; e++; }
            for (int p = 0; p < P; p++) {
                float lg = 0.f;
                for (int q = 0; q < P; q++) {
                    H[p][q] += Lamn[p * P + q];
                    lg += Lamn[p * P + q] * dd[q];
                }
                g[p] = dots[1 + p] - lg;
                prior += dd[p] * lg;
            }
            if (!final) {
                float ldh;
                int info = lu_solve(H, g, P, &ldh);
                bool bad = info != 0;
                for (int p = 0; p < P; p++) {
                    float v = g[p];
                    if (p >= n_amp && !isnan(v)) v = fminf(fmaxf(v, -step_cap), step_cap);
                    g[p] = v;
                    bad |= !isfinite(v);
                }
                failed |= bad;
                last_step = 0.f;
                for (int p = 0; p < P; p++) {
                    float v = bad ? 0.f : g[p];
                    float t = th[p] + v;
                    th[p] = p < n_amp ? fmaxf(t, 0.f) : t;
                    last_step = fmaxf(last_step, fabsf(v));
                }
            } else {
                float chi2 = dots[0], ldh;
                lu_solve(H, g, P, &ldh);                /* for ln |det H| */
                float qnan = __int_as_float(0x7fc00000);
                float phi = failed ? qnan : chi2 + prior;
                float ldiff = bad_chol ? qnan : 2.f * (ld_k - lndet0);
                for (int p = 0; p < P; p++) theta_out[(long)nk * P + p] = th[p];
                chi2_out[nk] = chi2; prior_out[nk] = prior; phi_out[nk] = phi;
                lnz_out[nk] = -0.5f * phi - 0.5f * ldh + 0.5f * logdet_lam - 0.5f * ldiff;
                step_out[nk] = last_step; failed_out[nk] = failed;
            }
        }
        __syncthreads();
    }
}

#ifndef __CUDACC_RTC__                         /* host launcher: nvcc only (NVRTC: tests/check_kernels_build.py) */
extern "C" int refine_f32(
    const float* C, const float* Lc0, const float* f, const float* A,
    const float* t1, const float* t2, const float* F1, const long long* idx1,
    const float* F2, const long long* idx2, const float* Lam, const float* mu, const float* theta0,
    int N, int K, int L, int P, int n_amp, int lnk, int n_iter, float step_cap,
    float* theta, float* chi2, float* prior, float* phi, float* lnz, float* step,
    unsigned char* failed, void* stream)
{
    if (L > RL || P > RP) return -1;
    refine_kernel<<<N * K, RT, 0, (cudaStream_t)stream>>>(C, Lc0, f, A, t1, t2, F1, idx1, F2, idx2, Lam,
        mu, theta0, K, L, P, n_amp, lnk, n_iter, step_cap, theta, chi2, prior, phi, lnz, step, failed);
    return (int)cudaGetLastError();
}
#endif
"""

def _define(name):
    return int(re.search(rf"#define {name} (\d+)", _SRC).group(1))


FUSED_TILE = _define("FT")         # screen.TILE: one source for the tile size
FUSED_LMAX = _define("FLMAX")      # pair_fused_kernel: max pixels L
REFINE_LMAX, REFINE_PMAX = _define("RL"), _define("RP")   # refine_kernel: max L and parameters
_BUILD = Path(__file__).resolve().parent / "_build"
# no fused multiply-adds, matching the torch path's rounding (also used by tests/check_kernels_build.py)
NVCC_FLAGS = ("-O3", "-fmad=false")
_lib = None
_err = None


def _nvcc():
    for cand in (os.environ.get("CUDA_HOME", "") + "/bin/nvcc", "/usr/local/cuda/bin/nvcc",
                 shutil.which("nvcc") or ""):
        if cand and Path(cand).exists():
            return cand
    return None


def _load():
    """Compile (once) and load the library; returns it or None."""
    global _lib, _err
    if _lib is not None or _err is not None:
        return _lib
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device")
        nvcc = _nvcc()
        if nvcc is None:
            raise RuntimeError("nvcc not found")
        major, minor = torch.cuda.get_device_capability()
        tag = hashlib.sha1((_SRC + f"{major}{minor}" + " ".join(NVCC_FLAGS)).encode()).hexdigest()[:12]
        so = _BUILD / f"pair_screen_{tag}.so"
        if not so.exists():
            _BUILD.mkdir(exist_ok=True)
            src = _BUILD / f"pair_screen_{tag}.cu"
            src.write_text(_SRC)
            tmp = so.with_suffix(".so.part")
            subprocess.run([nvcc, *NVCC_FLAGS, "-shared", "-Xcompiler", "-fPIC",
                            f"-arch=sm_{major}{minor}", "-o", str(tmp), str(src)],
                           check=True, capture_output=True, text=True)
            tmp.rename(so)
        _lib = ctypes.CDLL(str(so))
        _lib.pair_screen.restype = ctypes.c_int
        _lib.pair_fused.restype = ctypes.c_int
        _lib.refine_f32.restype = ctypes.c_int
    except Exception as e:                       # fall back to the torch path
        _err = e
        _lib = None
    return _lib


def available():
    return _load() is not None


def pair_screen_path(allow_torch=False):
    """The pair screen's code path, for a run's header: "cuda-kernel" when the fused kernel loads.
    Without it, exit with the reason unless allow_torch: the PyTorch path ranks pairs the same way
    but its float32 screen differs at the 1e-3 relative level, so the products are not the same."""
    if available():
        return "cuda-kernel"
    if allow_torch:
        print(f"WARNING: fused CUDA pair kernel unavailable ({_err}); using the PyTorch pair screen")
        return "torch"
    raise SystemExit(f"the fused CUDA pair kernel is unavailable ({_err}). Install nvcc (CUDA_HOME) "
                     "or pass --allow-torch-screen to use the slower PyTorch screen (results differ "
                     "at the 1e-3 level in the screen).")


def _ptr(t, keep, dtype=torch.float32):
    """Device pointer of a contiguous copy of t (kept alive in keep; None -> NULL). The kernels launch on
    torch's current stream, so they are ordered after the ops that made their inputs and before those that
    read their outputs, with no host synchronisation; the temporaries in keep may be freed when the
    wrapper returns, since the caching allocator only hands their memory to later work on that stream."""
    if t is None:
        return ctypes.c_void_p(0)
    t = t.contiguous()
    assert t.dtype == dtype and t.is_cuda, (t.dtype, t.device)
    keep.append(t)
    return ctypes.c_void_p(t.data_ptr())


def _out(t):
    """Device pointer of an output written in place (no copy)."""
    assert t.is_contiguous() and t.is_cuda
    return ctypes.c_void_p(t.data_ptr())


def _stream(t):
    return ctypes.c_void_p(torch.cuda.current_stream(t.device).cuda_stream)


def pair_elementwise(g_tt, g_tu, g_uu, st, sl, q11, q12, q22, ivc, kappa, lndet_lam, sum_q,
                     tsum, sec_frac_min, a_max, c_max, rd_min):
    """
    Kernel for one chunk of stars (slice sl). Gram matrices (nn, M, M) float32;
    st: template_stats of all stars (sliced here). Returns S, lnz, each
    (nn, M, M); the amplitudes of the pairs kept are recomputed by the caller
    (screen._pair_solve), so the kernel writes 2 arrays instead of 5.
    """
    lib = _load()
    nn, M, _ = g_tt.shape
    keep = []
    out = [torch.empty((nn, M, M), device=g_tt.device, dtype=torch.float32) for _ in range(2)]
    args = ([_ptr(t, keep) for t in (g_tt, g_tu, g_uu)]
            + [_ptr(st[k][sl], keep) for k in ("tt", "tu", "uu", "ty", "uy")]
            + [_ptr(v[sl], keep) for v in (q11, q12, q22, ivc, kappa, lndet_lam, sum_q)]
            + [_ptr(tsum, keep)]
            + [ctypes.c_float(x) for x in (sec_frac_min, a_max, c_max, rd_min)]
            + [ctypes.c_int(nn), ctypes.c_int(M)]
            + [_out(o) for o in out] + [_stream(g_tt)])
    err = lib.pair_screen(*args)                 # launch errors only; faults surface at the next sync
    if err:
        raise RuntimeError(f"pair_screen CUDA error {err}")
    return out


def pair_fused(T, U, st, pr, tsum, sec_frac_min, tau, active, cap, out, a_max, c_max, rd_min, retry=False):
    """
    One pass of the fused pair screen (screen.screen_pairs_fused; screen._fused_pass_torch is the same in
    PyTorch). T, U (N, M, L) float32 whitened templates, L <= 64; st template_stats; pr (q11, q12, q22,
    ivc, kappa, lndet_lam, sum_q) (N,); tau (N,) threshold; active (N,) bool, the stars evaluated; a_max,
    c_max, rd_min the screen's clamps (screen.py); retry: a later pass (only tiles with min S <= tau; the
    tile statistics of the first pass are kept). Writes out = (cnt (N,) int32, bS, bI (int32), bZ (N, cap),
    bmin, lm, ls (N, nb^2)) of the active stars, cnt zeroed by the caller.
    """
    lib = _load()
    N, M, L = T.shape
    keep = []
    args = ([_ptr(T, keep), _ptr(U, keep)] + [_ptr(st[k], keep) for k in ("tt", "tu", "uu", "ty", "uy")]
            + [_ptr(v, keep) for v in pr]
            + [_ptr(tsum, keep), _ptr(tau, keep), _ptr(active.to(torch.int32), keep, torch.int32)]
            + [ctypes.c_float(x) for x in (sec_frac_min, a_max, c_max, rd_min)]
            + [ctypes.c_int(x) for x in (N, M, L, cap, int(retry))]
            + [_out(t) for t in out] + [_stream(T)])
    err = lib.pair_fused(*args)
    if err:
        raise RuntimeError(f"pair_fused CUDA error {err}" + (" (L > 64)" if err == -1 else ""))


_REFINE_OUT = ("theta", "chi2", "chi2_prior", "phi", "lnZ", "step", "failed")   # the kernel's output order


def refine_f32(Lc0, C, f, A, t1, t2, theta0, Lam, mu, n_iter, F1, F2, lnk, step_cap):
    """
    refine's float32 pass with per-candidate template covariances, every candidate in one launch
    (refine_kernel; refine._refine_block is the same in PyTorch). Lc0, C (N, L, L), f (N, L), A (L,),
    t1, t2 (N, K, L) (t2 None for singles), theta0 (N, K, P), Lam (N, P, P), mu (P,) or per star
    (N, 1, P), all float32;
    F1, F2 refine.TemplateCov or None. Returns _refine_block's dict (failed bool, the rest float32).
    """
    lib = _load()
    N, K, L = t1.shape
    P = theta0.shape[-1]
    keep = []
    out = {k: torch.empty((N, K, P) if k == "theta" else (N, K), device=t1.device,
                          dtype=torch.bool if k == "failed" else torch.float32) for k in _REFINE_OUT}
    tab = [None if F is None else F.tables[torch.float32] for F in (F1, F2)]
    idx = [None if F is None else F.idx for F in (F1, F2)]
    args = ([_ptr(t, keep) for t in (C, Lc0, f, A, t1, t2)]
            + [_ptr(tab[0], keep), _ptr(idx[0], keep, torch.int64), _ptr(tab[1], keep), _ptr(idx[1], keep, torch.int64)]
            + [_ptr(t, keep) for t in (Lam, mu.expand(N, 1, P).reshape(N, P), theta0)]
            + [ctypes.c_int(x) for x in (N, K, L, P, 1 if t2 is None else 2, int(lnk), n_iter)]
            + [ctypes.c_float(step_cap)] + [_out(out[k]) for k in _REFINE_OUT] + [_stream(t1)])
    err = lib.refine_f32(*args)
    if err:
        raise RuntimeError(f"refine_f32 CUDA error {err}" + (" (L > 64 or P > 4)" if err == -1 else ""))
    return out
