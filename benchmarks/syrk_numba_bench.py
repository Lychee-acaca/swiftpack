
# reference material: https://netlib.org/lapack/explore-html/d4/d6e/group__herk_ga09ec411a6b845c47efb0bc8bd3283b03.html

import argparse
import os
import sys
import time
from pathlib import Path
from statistics import median
from types import FunctionType

# Set single-threaded execution for external BLAS libraries to ensure reproducible benchmarks
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    os.environ["MPLBACKEND"] = "Agg"
    # Respect CPU affinity and the per-task allocation on a shared node.
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    allocated = int(os.getenv("SLURM_CPUS_PER_TASK", "1" if "SLURM_JOB_ID" in os.environ else available))
    requested = int(os.getenv("NUMBA_NUM_THREADS", min(8, available)))
    os.environ["NUMBA_NUM_THREADS"] = str(max(1, min(requested, allocated, available)))

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg.blas import dsyrk
from numba import njit, prange

BS = 64
L2 = 64
L1 = 64


# ---------------------------------------------------------
# Baseline 0: Pure Python
# ---------------------------------------------------------
def v00_python(X, C, alpha, beta, upper):
    n, k = X.shape
    for i in range(n):
        for j in range(i, n) if upper else range(i + 1):
            s = 0.0
            for l in range(k):
                s += X[i, l] * X[j, l]
            C[i, j] = alpha * s + beta * C[i, j]


# ---------------------------------------------------------
# Baseline 1: Naive SYRK in Numba
# ---------------------------------------------------------
@njit
def v01_numba(X, C, a, b, u):
    n, k = X.shape
    for i in range(n):
        for j in range(i, n) if u else range(i + 1):
            s = 0.0
            for l in range(k):
                s += X[i, l] * X[j, l]
            C[i, j] = a * s + b * C[i, j]


# ---------------------------------------------------------
# Baseline 2: Loop Order Permutations (6 explicit functions)
# IJL and JIL are theoretically the fastest
# as the innermost loop accesses contiguous rows of X
# ---------------------------------------------------------
@njit
def v02_ijl(X, C, a, b, u):
    n, k = X.shape
    for i in range(n):
        for j in range(i, n) if u else range(i + 1):
            s = 0.0
            for l in range(k):
                s += X[i, l] * X[j, l]
            C[i, j] = a * s + b * C[i, j]


@njit
def v02_ilj(X, C, a, b, u):
    n, k = X.shape
    # Scale only the selected triangle before accumulating partial products.
    for row in range(n):
        for col in range(row, n) if u else range(row + 1):
            C[row, col] *= b
    for i in range(n):
        for l in range(k):
            ai = a * X[i, l]
            for j in range(i, n) if u else range(i + 1):
                C[i, j] += ai * X[j, l]


@njit
def v02_jil(X, C, a, b, u):
    n, k = X.shape
    for j in range(n):
        for i in range(j + 1) if u else range(j, n):
            s = 0.0
            for l in range(k):
                s += X[i, l] * X[j, l]
            C[i, j] = a * s + b * C[i, j]


@njit
def v02_jli(X, C, a, b, u):
    n, k = X.shape
    # Scale only the selected triangle before accumulating partial products.
    for row in range(n):
        for col in range(row, n) if u else range(row + 1):
            C[row, col] *= b
    for j in range(n):
        for l in range(k):
            aj = a * X[j, l]
            for i in range(j + 1) if u else range(j, n):
                C[i, j] += X[i, l] * aj


@njit
def v02_lij(X, C, a, b, u):
    n, k = X.shape
    # Scale only the selected triangle before accumulating partial products.
    for row in range(n):
        for col in range(row, n) if u else range(row + 1):
            C[row, col] *= b
    for l in range(k):
        for i in range(n):
            ai = a * X[i, l]
            for j in range(i, n) if u else range(i + 1):
                C[i, j] += ai * X[j, l]


@njit
def v02_lji(X, C, a, b, u):
    n, k = X.shape
    # Scale only the selected triangle before accumulating partial products.
    for row in range(n):
        for col in range(row, n) if u else range(row + 1):
            C[row, col] *= b
    for l in range(k):
        for j in range(n):
            aj = a * X[j, l]
            for i in range(j + 1) if u else range(j, n):
                C[i, j] += X[i, l] * aj


# ---------------------------------------------------------
# Baseline 3: Manual loop unrolling (Lecture 05)
# ---------------------------------------------------------
@njit
def v03_unroll4(X, C, a, b, u):
    n, k = X.shape
    lim = k - (k % 4)
    for i in range(n):
        for j in range(i, n) if u else range(i + 1):
            s0 = s1 = s2 = s3 = 0.0
            for l in range(0, lim, 4):
                s0 += X[i, l] * X[j, l]
                s1 += X[i, l + 1] * X[j, l + 1]
                s2 += X[i, l + 2] * X[j, l + 2]
                s3 += X[i, l + 3] * X[j, l + 3]
            s = s0 + s1 + s2 + s3
            for l in range(lim, k):
                s += X[i, l] * X[j, l]
            C[i, j] = a * s + b * C[i, j]


# ---------------------------------------------------------
# Baseline 4: Manual unrolling + Fastmath
# ---------------------------------------------------------
@njit(fastmath=True)
def v04_unroll4_fastmath(X, C, a, b, u):
    n, k = X.shape
    lim = k - (k % 4)
    for i in range(n):
        for j in range(i, n) if u else range(i + 1):
            s0 = s1 = s2 = s3 = 0.0
            for l in range(0, lim, 4):
                s0 += X[i, l] * X[j, l]
                s1 += X[i, l + 1] * X[j, l + 1]
                s2 += X[i, l + 2] * X[j, l + 2]
                s3 += X[i, l + 3] * X[j, l + 3]
            s = s0 + s1 + s2 + s3
            for l in range(lim, k):
                s += X[i, l] * X[j, l]
            C[i, j] = a * s + b * C[i, j]


# ---------------------------------------------------------
# Baseline 5: Fastmath only (original IJL reduction)
# Fastmath may already enable compiler-level loop unrolling and vectorization,
# so additional manual unrolling can reduce performance
# ---------------------------------------------------------
@njit(fastmath=True)
def v05_fastmath(X, C, a, b, u):
    n, k = X.shape
    for i in range(n):
        for j in range(i, n) if u else range(i + 1):
            s = 0.0
            for l in range(k):
                s += X[i, l] * X[j, l]
            C[i, j] = a * s + b * C[i, j]


# ---------------------------------------------------------
# Baseline 6: Parallel Loop Versions
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v06_parallel_i(X, C, a, b, u):
    n, k = X.shape
    for i in prange(n):
        for j in range(i, n) if u else range(i + 1):
            s = 0.0
            for l in range(k):
                s += X[i, l] * X[j, l]
            C[i, j] = a * s + b * C[i, j]


@njit(parallel=True, fastmath=True)
def v06_parallel_j(X, C, a, b, u):
    n, k = X.shape
    for j in prange(n):
        for i in range(j + 1) if u else range(j, n):
            s = 0.0
            for l in range(k):
                s += X[i, l] * X[j, l]
            C[i, j] = a * s + b * C[i, j]


@njit(parallel=True, fastmath=True)
def v06_parallel_l(X, C, a, b, u):
    n, k = X.shape
    for i in range(n):
        for j in range(i, n) if u else range(i + 1):
            s = 0.0
            for l in prange(k):
                s += X[i, l] * X[j, l]
            C[i, j] = a * s + b * C[i, j]


# ---------------------------------------------------------
# Baseline 7: Blocked (Tiled) Parallel I Code
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v07_blocked_scalar(X, C, a, b, u):
    n, k = X.shape
    nb = (n + BS - 1) // BS
    for bi in prange(nb):
        is_ = bi * BS
        ie = min(n, is_ + BS)
        for bj in range(nb):
            if (u and bj < bi) or ((not u) and bj > bi):
                continue
            js = bj * BS
            je = min(n, js + BS)
            for i in range(is_, ie):
                for j in range(max(i, js) if u else js, je if u else min(i + 1, je)):
                    s = 0.0
                    for lb in range(0, k, BS):
                        for l in range(lb, min(lb + BS, k)):
                            s += X[i, l] * X[j, l]
                    C[i, j] = a * s + b * C[i, j]


# ---------------------------------------------------------
# Baseline 8: Remove scalar K blocking (V07 + one change)
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v08_full_k_scalar(X, C, a, b, u):
    n, k = X.shape
    nb = (n + BS - 1) // BS
    for bi in prange(nb):
        is_ = bi * BS
        ie = min(n, is_ + BS)
        for bj in range(nb):
            if (u and bj < bi) or ((not u) and bj > bi):
                continue
            js = bj * BS
            je = min(n, js + BS)
            for i in range(is_, ie):
                for j in range(max(i, js) if u else js, je if u else min(i + 1, je)):
                    s = 0.0
                    for l in range(k):
                        s += X[i, l] * X[j, l]
                    C[i, j] = a * s + b * C[i, j]


# Map a flat task ID to its corresponding triangular block coordinates.
# Example (nb=4): result C decomposed to 4*4 blocks, for upper case
# 0 1 2 3
# x 4 5 6
# x x 7 8
# x x x 9
# task=2 -> (0, 2)
# task=7 -> (2, 2)
@njit
def triangular_task_coords(task, nb):
    row = int((2 * nb + 1 - np.sqrt((2 * nb + 1)**2 - 8 * task)) / 2)
    col = row + task - row * (2 * nb - row + 1) // 2
    return row, col


# ---------------------------------------------------------
# Baseline 9: Balanced flat triangular tasks (V08 + one change)
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v09_flat_tri_tasks(X, C, a, b, u):
    n, k = X.shape
    nb = (n + BS - 1) // BS
    nt = nb * (nb + 1) // 2  # total number of blocks from C
    for task in prange(nt):
        br, bc = triangular_task_coords(task, nb)
        bi = int(br if u else bc)
        bj = int(bc if u else br)
        is_ = bi * BS
        ie = min(n, is_ + BS)
        js = bj * BS
        je = min(n, js + BS)
        for i in range(is_, ie):
            for j in range(max(i, js) if u else js, je if u else min(i + 1, je)):
                s = 0.0
                for l in range(k):
                    s += X[i, l] * X[j, l]
                C[i, j] = a * s + b * C[i, j]


# ---------------------------------------------------------
# Baseline 10: Full-K block np.dot (V09 + one change)
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v10_blocked_dot(X, C, a, b, u):
    n, k = X.shape
    nb = (n + BS - 1) // BS
    nt = nb * (nb + 1) // 2
    for task in prange(nt):
        br, bc = triangular_task_coords(task, nb)
        bi = int(br if u else bc)
        bj = int(bc if u else br)
        is_ = bi * BS
        ie = min(n, is_ + BS)
        js = bj * BS
        je = min(n, js + BS)
        tmp = np.dot(X[is_:ie, :], X[js:je, :].T)
        for i in range(is_, ie):
            for j in range(max(i, js) if u else js, je if u else min(i + 1, je)):
                C[i, j] = a * tmp[i - is_, j - js] + b * C[i, j]


# ---------------------------------------------------------
# Baseline 11: Diagonal scalar fast path (V10 + one change)
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v11_diagonal_fastpath(X, C, a, b, u):
    n, k = X.shape
    nb = (n + BS - 1) // BS
    nt = nb * (nb + 1) // 2
    for task in prange(nt):
        br, bc = triangular_task_coords(task, nb)
        bi = int(br if u else bc)
        bj = int(bc if u else br)
        is_ = bi * BS
        ie = min(n, is_ + BS)
        js = bj * BS
        je = min(n, js + BS)
        if bi == bj:
            for i in range(is_, ie):
                for j in range(i, je) if u else range(js, i + 1):
                    s = 0.0
                    for l in range(k):
                        s += X[i, l] * X[j, l]
                    C[i, j] = a * s + b * C[i, j]
        else:
            tmp = np.dot(X[is_:ie, :], X[js:je, :].T)
            for i in range(is_, ie):
                for j in range(js, je):
                    C[i, j] = a * tmp[i - is_, j - js] + b * C[i, j]


# ---------------------------------------------------------
# Baseline 12: Temporary C copy-in/out (V11 + one change)
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v12_temp_copy(X, C, a, b, u):
    n, k = X.shape
    nb = (n + BS - 1) // BS
    nt = nb * (nb + 1) // 2
    for task in prange(nt):
        br, bc = triangular_task_coords(task, nb)
        bi = int(br if u else bc)
        bj = int(bc if u else br)
        is_ = bi * BS
        ie = min(n, is_ + BS)
        js = bj * BS
        je = min(n, js + BS)
        if bi == bj:
            # Keep V11's diagonal scalar fast path: calculate only the selected triangle.
            temp = C[is_:ie, js:je].copy()
            for i in range(is_, ie):
                for j in range(i, je) if u else range(js, i + 1):
                    s = 0.0
                    for l in range(k):
                        s += X[i, l] * X[j, l]
                    temp[i - is_, j - js] = a * s + b * temp[i - is_, j - js]
            for i in range(is_, ie):
                for j in range(i, je) if u else range(js, i + 1):
                    C[i, j] = temp[i - is_, j - js]
        else:
            # Off-diagonal: copy C in, compute full-K dot, then copy out.
            temp = C[is_:ie, js:je].copy()
            temp *= b
            temp += a * np.dot(X[is_:ie, :], X[js:je, :].T)
            for i in range(is_, ie):
                for j in range(js, je):
                    C[i, j] = temp[i - is_, j - js]


# ---------------------------------------------------------
# Baseline 13: Two-level output tiling (V11 + one change)
# Branch directly from V11: no temporary C copy-in/out.
# Keep V11's diagonal scalar path and full-K dot.
# Only subdivide off-diagonal output tiles into L1 subtiles.
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v13_two_level(X, C, a, b, u):
    n, k = X.shape
    nb = (n + L2 - 1) // L2
    nt = nb * (nb + 1) // 2
    for task in prange(nt):
        br, bc = triangular_task_coords(task, nb)
        bi = int(br if u else bc)
        bj = int(bc if u else br)
        is2 = bi * L2
        ie2 = min(n, is2 + L2)
        js2 = bj * L2
        je2 = min(n, js2 + L2)
        if bi == bj:
            # V11 diagonal scalar fast path: update C directly.
            for i in range(is2, ie2):
                for j in range(i, je2) if u else range(js2, i + 1):
                    s = 0.0
                    for l in range(k):
                        s += X[i, l] * X[j, l]
                    C[i, j] = a * s + b * C[i, j]
        else:
            # V11 full-K dot and direct C update, with L1 output subtiles.
            for is1 in range(is2, ie2, L1):
                ie1 = min(ie2, is1 + L1)
                for js1 in range(js2, je2, L1):
                    je1 = min(je2, js1 + L1)
                    tmp = np.dot(X[is1:ie1, :], X[js1:je1, :].T)
                    for i in range(is1, ie1):
                        for j in range(js1, je1):
                            C[i, j] = a * tmp[i - is1, j - js1] + b * C[i, j]


# ---------------------------------------------------------
# V14 setup: build the task map outside the timed kernel.
# Reuse it for every invocation of the same output dimension and L2.
# ---------------------------------------------------------
def prepare_triangular_task_lookup(n):
    nb = (n + L2 - 1) // L2
    nt = nb * (nb + 1) // 2
    task_row = np.empty(nt, dtype=np.int64)
    task_col = np.empty(nt, dtype=np.int64)
    t = 0
    for br in range(nb):
        for bc in range(br, nb):
            task_row[t] = br
            task_col[t] = bc
            t += 1
    return task_row, task_col


# ---------------------------------------------------------
# Baseline 14: triangular task coordinate lookup table (V13 + one change)
# Avoid per-task sqrt; task-map construction is external to this kernel.
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v14_task_lookup(X, C, a, b, u, task_row, task_col):
    n, k = X.shape
    nb = (n + L2 - 1) // L2
    nt = nb * (nb + 1) // 2
    for task in prange(nt):
        br = task_row[task]
        bc = task_col[task]
        bi = int(br if u else bc)
        bj = int(bc if u else br)
        is2 = bi * L2
        ie2 = min(n, is2 + L2)
        js2 = bj * L2
        je2 = min(n, js2 + L2)
        if bi == bj:
            # V11 diagonal scalar fast path: update C directly.
            for i in range(is2, ie2):
                for j in range(i, je2) if u else range(js2, i + 1):
                    s = 0.0
                    for l in range(k):
                        s += X[i, l] * X[j, l]
                    C[i, j] = a * s + b * C[i, j]
        else:
            # V11 full-K dot and direct C update, with L1 output subtiles.
            for is1 in range(is2, ie2, L1):
                ie1 = min(ie2, is1 + L1)
                for js1 in range(js2, je2, L1):
                    je1 = min(je2, js1 + L1)
                    tmp = np.dot(X[is1:ie1, :], X[js1:je1, :].T)
                    for i in range(is1, ie1):
                        for j in range(js1, je1):
                            C[i, j] = a * tmp[i - is1, j - js1] + b * C[i, j]


# ---------------------------------------------------------
# Baseline 15: Hoist UPLO selection outside the parallel task loops.
# Inherits V14 lookup table, full-K dot, two-level output tiling,
# diagonal scalar fast path, and direct C updates unchanged.
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v15_hoisted_uplo(X, C, a, b, u, task_row, task_col):
    n, k = X.shape
    nb = (n + L2 - 1) // L2
    nt = nb * (nb + 1) // 2
    if u:
        for task in prange(nt):
            br = task_row[task]
            bc = task_col[task]
            bi = int(br)
            bj = int(bc)
            is2 = bi * L2
            ie2 = min(n, is2 + L2)
            js2 = bj * L2
            je2 = min(n, js2 + L2)
            if bi == bj:
                for i in range(is2, ie2):
                    for j in range(i, je2):
                        s = 0.0
                        for l in range(k):
                            s += X[i, l] * X[j, l]
                        C[i, j] = a * s + b * C[i, j]
            else:
                for is1 in range(is2, ie2, L1):
                    ie1 = min(ie2, is1 + L1)
                    for js1 in range(js2, je2, L1):
                        je1 = min(je2, js1 + L1)
                        tmp = np.dot(X[is1:ie1, :], X[js1:je1, :].T)
                        for i in range(is1, ie1):
                            for j in range(js1, je1):
                                C[i, j] = a * tmp[i - is1, j - js1] + b * C[i, j]
    else:
        for task in prange(nt):
            br = task_row[task]
            bc = task_col[task]
            bi = int(bc)
            bj = int(br)
            is2 = bi * L2
            ie2 = min(n, is2 + L2)
            js2 = bj * L2
            je2 = min(n, js2 + L2)
            if bi == bj:
                for i in range(is2, ie2):
                    for j in range(js2, i + 1):
                        s = 0.0
                        for l in range(k):
                            s += X[i, l] * X[j, l]
                        C[i, j] = a * s + b * C[i, j]
            else:
                for is1 in range(is2, ie2, L1):
                    ie1 = min(ie2, is1 + L1)
                    for js1 in range(js2, je2, L1):
                        je1 = min(je2, js1 + L1)
                        tmp = np.dot(X[is1:ie1, :], X[js1:je1, :].T)
                        for i in range(is1, ie1):
                            for j in range(js1, je1):
                                C[i, j] = a * tmp[i - is1, j - js1] + b * C[i, j]


# ---------------------------------------------------------
# Baseline 16: 4-output diagonal fusion (V15 + one change).
# Only fuse four adjacent scalar diagonal-tile dot products to reuse X[i,l].
# Keep triangle-only work, full K, task lookup, UPLO hoisting and
# off-diagonal full-K BLAS dot/output tiling byte-for-byte identical to V15.
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def v16_diagonal_multioutput(X, C, a, b, u, task_row, task_col):
    n, k = X.shape
    nb = (n + L2 - 1) // L2
    nt = nb * (nb + 1) // 2
    if u:
        for task in prange(nt):
            br = task_row[task]
            bc = task_col[task]
            bi = int(br)
            bj = int(bc)
            is2 = bi * L2
            ie2 = min(n, is2 + L2)
            js2 = bj * L2
            je2 = min(n, js2 + L2)
            if bi == bj:
                for i in range(is2, ie2):
                    # Four adjacent upper-triangle outputs share X[i, l].
                    j = i
                    while j + 3 < je2:
                        s0 = s1 = s2 = s3 = 0.0
                        for l in range(k):
                            xi = X[i, l]
                            s0 += xi * X[j, l]
                            s1 += xi * X[j + 1, l]
                            s2 += xi * X[j + 2, l]
                            s3 += xi * X[j + 3, l]
                        C[i, j] = a * s0 + b * C[i, j]
                        C[i, j + 1] = a * s1 + b * C[i, j + 1]
                        C[i, j + 2] = a * s2 + b * C[i, j + 2]
                        C[i, j + 3] = a * s3 + b * C[i, j + 3]
                        j += 4
                    # Tail: one to three outputs, same scalar math as V15.
                    for jj in range(j, je2):
                        s = 0.0
                        for l in range(k):
                            s += X[i, l] * X[jj, l]
                        C[i, jj] = a * s + b * C[i, jj]
            else:
                for is1 in range(is2, ie2, L1):
                    ie1 = min(ie2, is1 + L1)
                    for js1 in range(js2, je2, L1):
                        je1 = min(je2, js1 + L1)
                        tmp = np.dot(X[is1:ie1, :], X[js1:je1, :].T)
                        for i in range(is1, ie1):
                            for j in range(js1, je1):
                                C[i, j] = a * tmp[i - is1, j - js1] + b * C[i, j]
    else:
        for task in prange(nt):
            br = task_row[task]
            bc = task_col[task]
            bi = int(bc)
            bj = int(br)
            is2 = bi * L2
            ie2 = min(n, is2 + L2)
            js2 = bj * L2
            je2 = min(n, js2 + L2)
            if bi == bj:
                for i in range(is2, ie2):
                    # Four adjacent lower-triangle outputs share X[i, l].
                    j = js2
                    while j + 3 <= i:
                        s0 = s1 = s2 = s3 = 0.0
                        for l in range(k):
                            xi = X[i, l]
                            s0 += xi * X[j, l]
                            s1 += xi * X[j + 1, l]
                            s2 += xi * X[j + 2, l]
                            s3 += xi * X[j + 3, l]
                        C[i, j] = a * s0 + b * C[i, j]
                        C[i, j + 1] = a * s1 + b * C[i, j + 1]
                        C[i, j + 2] = a * s2 + b * C[i, j + 2]
                        C[i, j + 3] = a * s3 + b * C[i, j + 3]
                        j += 4
                    # Tail: one to three outputs, same scalar math as V15.
                    for jj in range(j, i + 1):
                        s = 0.0
                        for l in range(k):
                            s += X[i, l] * X[jj, l]
                        C[i, jj] = a * s + b * C[i, jj]
            else:
                for is1 in range(is2, ie2, L1):
                    ie1 = min(ie2, is1 + L1)
                    for js1 in range(js2, je2, L1):
                        je1 = min(je2, js1 + L1)
                        tmp = np.dot(X[is1:ie1, :], X[js1:je1, :].T)
                        for i in range(is1, ie1):
                            for j in range(js1, je1):
                                C[i, j] = a * tmp[i - is1, j - js1] + b * C[i, j]


# 17 Reference BLAS: SciPy DSYRK updates only the selected triangle.
def v17_blas_dsyrk(X, C, a, b, u):
    C[:, :] = dsyrk(alpha=a, a=np.asfortranarray(X), beta=b,
                    c=np.array(C, order='F', copy=True),
                    trans=0, lower=0 if u else 1, overwrite_c=1)


FUNCTIONS = [
    (fn.__name__, fn) for fn in [
        v00_python, v01_numba,
        v02_ijl, v02_ilj, v02_jil,
        v02_jli, v02_lij, v02_lji,
        v03_unroll4, v04_unroll4_fastmath,
        v05_fastmath,
        v06_parallel_i, v06_parallel_j, v06_parallel_l,
        v07_blocked_scalar,
        v08_full_k_scalar, v09_flat_tri_tasks,
        v10_blocked_dot, v11_diagonal_fastpath,
        v12_temp_copy, v13_two_level,
        v14_task_lookup, v15_hoisted_uplo,
        v16_diagonal_multioutput,
        v17_blas_dsyrk,
    ]
]

# Kernels that receive the precomputed triangular task table.
# Derive method names from the functions to avoid stale string references.
LOOKUP_METHODS = frozenset(fn.__name__ for fn in (
    v14_task_lookup, v15_hoisted_uplo, v16_diagonal_multioutput
))


def prepare(A, C, trans='N', uplo='U'):
    if not isinstance(trans, str) or trans.upper() not in ('N', 'T', 'C'):
        raise ValueError('trans must be N, T, or C')
    if not isinstance(uplo, str) or uplo.upper() not in ('U', 'L'):
        raise ValueError('uplo must be U or L')
    A = np.asarray(A)
    if A.dtype != np.float64 or C.dtype != np.float64:
        raise TypeError('This real SYRK benchmark requires float64 arrays')
    if A.ndim != 2 or C.ndim != 2:
        raise ValueError('A and C must be 2-D')
    X = A if trans.upper() == 'N' else A.T
    if C.shape != (X.shape[0], X.shape[0]):
        raise ValueError('C shape must be (n,n) for op(A) shape (n,k)')
    if not C.flags.writeable:
        raise ValueError('C must be writable')
    if np.shares_memory(A, C):
        raise ValueError('A and C may not alias in this implementation')
    return X, uplo.upper() == 'U'


def syrk(A, C, alpha=1.0, beta=0.0, trans='N', uplo='U', method=v16_diagonal_multioutput.__name__, task_lookup=None):
    """BLAS-style real SYRK, updates C in place; returns C."""
    X, u = prepare(A, C, trans, uplo)
    try:
        fn = dict(FUNCTIONS)[method]
    except KeyError:
        raise ValueError('unknown method: ' + str(method)) from None
    if method in LOOKUP_METHODS:
        # The benchmark passes a prebuilt table; standalone calls can build one here.
        if task_lookup is None:
            task_lookup = prepare_triangular_task_lookup(X.shape[0])
        fn(X, C, float(alpha), float(beta), u, task_lookup[0], task_lookup[1])
    else:
        fn(X, C, float(alpha), float(beta), u)
    return C


def reference(X, C0, alpha, beta, u):
    out = C0.copy()
    v17_blas_dsyrk(X, out, alpha, beta, u)
    return out


def test_all(verbose=True):
    # Odd, non-tile-aligned and rectangular shapes; exact untouched triangle test.
    cases = [(1, 3), (5, 7), (17, 9), (33, 35), (65, 13)]
    for n, k in cases:
        rng = np.random.default_rng(200 + n)
        for u in (True, False):
            for trans in ('N', 'T'):
                X0 = rng.normal(size=(n, k))
                A = X0 if trans == 'N' else X0.T.copy()
                C0 = rng.normal(size=(n, n))
                X = X0
                expected = reference(X, C0, 1.25, -0.4, u)
                opposite = np.tril_indices(n, -1) if u else np.triu_indices(n, 1)
                task_lookup = prepare_triangular_task_lookup(n)
                for name, fn in FUNCTIONS:
                    if name == v00_python.__name__ and n > 33: continue
                    if name == v06_parallel_l.__name__ and n > 1: continue  # excessive per-dot nested scheduling
                    got = C0.copy()
                    syrk(A, got, 1.25, -0.4, trans, 'U' if u else 'L', name, task_lookup=task_lookup if name in LOOKUP_METHODS else None)
                    if not np.array_equal(got[opposite], C0[opposite]):
                        raise AssertionError(f'{name} wrote the inactive triangle at {(n, k, u, trans)}')
                    if not np.allclose(got, expected, rtol=2e-9, atol=2e-9):
                        err = np.max(np.abs(got - expected))
                        raise AssertionError(f'{name} incorrect at {(n, k, u, trans)}; max err {err}')
        if verbose: print(f'PASS n={n}, k={k}, both UPLO and TRANS')
    if verbose: print('ALL TESTS PASS')


# ---------------------------------------------------------
# Execution & Benchmarking Routine
# ---------------------------------------------------------
def run_benchmark(matrix_size, alpha, beta,
                  trans, uplo):
    global N, K
    N, K = matrix_size

    np.random.seed(42)
    X = np.random.randn(N, K).astype(np.float64)
    A = X if trans == 'N' else X.T.copy()
    C = np.random.randn(N, N).astype(np.float64)
    C_initial = C.copy()

    # Compute ground truth reference solution for correctness verification
    C_expected = reference(X, C_initial, alpha, beta, uplo == 'U')
    total_flops = float(N * (N + 1) * K)

    def measure(fn, warmup=True, reps=9):
        C[:, :] = C_initial
        if warmup:
            fn(A, C, alpha, beta, trans, uplo)

        # Correctness check against reference matrix C_expected
        C[:, :] = C_initial
        fn(A, C, alpha, beta, trans, uplo)
        is_correct = np.allclose(C, C_expected, rtol=1e-5, atol=1e-5)

        start = time.perf_counter()
        for _ in range(reps):
            C[:, :] = C_initial
            fn(A, C, alpha, beta, trans, uplo)
        elapsed = (time.perf_counter() - start) / reps
        gflops = (total_flops / elapsed) / 1e9

        return gflops, elapsed, is_correct

    results = []

    # 0. Pure Python (Run on a smaller dimension if N is large to prevent lockups)
    N_py, K_py = min(N, 128), min(K, 128)
    X_py = X[:N_py, :K_py].copy()
    A_py = X_py if trans == 'N' else X_py.T.copy()
    C_py = C_initial[:N_py, :N_py].copy()
    C_py_expected = reference(X_py, C_py, alpha, beta, uplo == 'U')

    t0 = time.perf_counter()
    syrk(A_py, C_py, alpha, beta, trans, uplo, v00_python.__name__)
    py_elapsed = time.perf_counter() - t0
    py_gflops = (N_py * (N_py + 1) * K_py / py_elapsed) / 1e9
    py_correct = np.allclose(C_py, C_py_expected, rtol=1e-5, atol=1e-5)

    results.append((v00_python.__name__, py_gflops, py_elapsed, py_correct))

    # V14/V15/V16 lookup table prepared outside the timed region.
    task_lookup = prepare_triangular_task_lookup(N)

    # Baseline functions list
    functions = [(name, name) for name, _ in FUNCTIONS if name != v00_python.__name__]

    for name, method in functions:
        def invoke(A_, C_, alpha_, beta_, trans_, uplo_, method_=method):
            return syrk(A_, C_, alpha_, beta_, trans_, uplo_, method_,
                        task_lookup=task_lookup if method_ in LOOKUP_METHODS else None)

        gflops, elapsed, is_correct = measure(invoke)
        results.append((name, gflops, elapsed, is_correct))

    return results


def _specialize_tuning_kernel(fn, **constants):
    """Give each candidate its own compile-time tile constants."""
    namespace = {**fn.__globals__, **constants}
    return FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__)


def _measure_tuning_kernel(kernel, X, C_initial, expected, alpha, beta, upper,
                           task_lookup, reps):
    C = C_initial.copy()
    args = (X, C, alpha, beta, upper, *task_lookup)
    kernel(*args)
    np.testing.assert_allclose(C, expected, rtol=1e-5, atol=1e-5)
    inactive = (np.tril_indices(C.shape[0], -1) if upper
                else np.triu_indices(C.shape[0], 1))
    np.testing.assert_array_equal(C[inactive], C_initial[inactive])

    samples = []
    for _ in range(reps):
        np.copyto(C, C_initial)
        start = time.perf_counter()
        kernel(*args)
        samples.append(time.perf_counter() - start)
    n, k = X.shape
    return n * (n + 1) * k / median(samples) / 1e9


def _plot_tuning_stage(bs_rates, v16_rates, title, output):
    fig, (bar, panel) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    sizes = sorted(bs_rates)
    bars = bar.bar([str(size) for size in sizes], [bs_rates[s] for s in sizes], color="skyblue", edgecolor="navy")
    bars[sizes.index(max(bs_rates, key=bs_rates.get))].set_facecolor("steelblue")
    bar.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    bar.set(xlabel="BS", title="V11 block size", ylim=(0, 1.2 * max(bs_rates.values())))

    outer = sorted({l2 for l2, _ in v16_rates})
    for l1 in sorted({l1 for _, l1 in v16_rates}):
        pairs = [(i, v16_rates[l2, l1]) for i, l2 in enumerate(outer) if (l2, l1) in v16_rates]
        panel.plot(*zip(*pairs), marker="o", label=str(l1))
    l2, l1 = max(v16_rates, key=v16_rates.get)
    panel.scatter(outer.index(l2), v16_rates[l2, l1], s=160, marker="*", zorder=5,
                  color="#ffbe44", edgecolor="#402900")
    panel.set_xticks(range(len(outer)), labels=outer)
    panel.set(xlabel="L2", title=f"V16 peak at L2={l2}, L1={l1}",
              ylim=(0, 1.15 * max(v16_rates.values())))
    panel.legend(title="L1", loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    for ax in (bar, panel):
        ax.set_ylabel("Effective GFLOP/s")
        ax.set_axisbelow(True)
        ax.grid(True, which="both", ls="--", alpha=0.5)
    fig.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def _plot_tuning_summary(v11, v16, title, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for ax, name, results in zip(axes, ("V11", "V16"), (v11, v16)):
        configs, rates = zip(*results)
        bars = ax.bar(range(3), rates, color="skyblue", edgecolor="navy")
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xticks(
            range(3),
            [f"{stage}\n{config}" for stage, config in zip(
                ("Default", "Coarse best", "Final best"), configs
            )],
        )
        ax.set_title(name)
        ax.set_axisbelow(True)
        ax.grid(True, which="both", ls="--", alpha=0.5)
    axes[0].set_ylabel("Effective GFLOP/s")
    axes[0].set_ylim(0, 1.25 * max(t for _, t in (*v11, *v16)))
    fig.suptitle(title)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def _fine_tile_sizes(center, coarse_sizes):
    """Refine the interval bounded by the nearest sampled sizes."""
    sizes = sorted(set(coarse_sizes))
    index = sizes.index(center)
    lower = sizes[max(0, index - 1)]
    upper = sizes[min(len(sizes) - 1, index + 1)]
    # Use step 8 for local intervals, increasing it for broad intervals.
    step = 8 * max(1, (upper - lower + 63) // 64)
    return sorted({lower, center, upper, *range(lower, upper + 1, step)})


def tune_tiles(n, k, alpha, beta, trans, uplo, output, reps=9):
    """Time tile configurations at one problem size, with setup outside timing."""
    from numba import get_num_threads

    rng = np.random.default_rng(42)
    X = rng.standard_normal((n, k))
    A = X if trans == "N" else X.T.copy()
    C_initial = rng.standard_normal((n, n))
    X, upper = prepare(A, C_initial, trans, uplo)
    expected = reference(X, C_initial, alpha, beta, upper)

    bs_rates = {}
    v16_rates = {}
    task_lookups = {}

    def measure_bs(bs):
        if bs < 8 or bs in bs_rates:
            return
        kernel = njit(parallel=True, fastmath=True)(
            _specialize_tuning_kernel(v11_diagonal_fastpath.py_func, BS=bs)
        )
        rate = _measure_tuning_kernel(
            kernel, X, C_initial, expected, alpha, beta, upper, (), reps
        )
        bs_rates[bs] = rate
        print(f"V11 BS={bs:>3}: {rate:.3f} GFLOP/s  PASS", flush=True)

    def measure_v16(l2, l1):
        if not 8 <= l1 <= l2 or (l2, l1) in v16_rates:
            return
        if l2 not in task_lookups:
            build_lookup = _specialize_tuning_kernel(prepare_triangular_task_lookup, L2=l2)
            task_lookups[l2] = build_lookup(n)
        kernel = njit(parallel=True, fastmath=True)(
            _specialize_tuning_kernel(v16_diagonal_multioutput.py_func, L1=l1, L2=l2)
        )
        rate = _measure_tuning_kernel(
            kernel, X, C_initial, expected, alpha, beta, upper, task_lookups[l2], reps
        )
        v16_rates[l2, l1] = rate
        print(f"V16 L2={l2:>3}, L1={l1:>3}: {rate:.3f} GFLOP/s  PASS", flush=True)

    print("Coarse tile search", flush=True)
    for bs in sorted({8, 16, 32, 64, 128, 256, 512, BS}):
        measure_bs(bs)
    for l2 in sorted({16, 32, 64, 128, 256, L2}):
        for l1 in sorted({16, 32, 64, 128, l2, L1}):
            measure_v16(l2, l1)

    coarse_bs = max(bs_rates, key=bs_rates.get)
    coarse_l2, coarse_l1 = max(v16_rates, key=v16_rates.get)
    output = Path(output)
    coarse_output = output.with_stem(f"{output.stem}_coarse")
    fine_output = output.with_stem(f"{output.stem}_fine")
    title = f"SYRK · N={n}, K={k} · {get_num_threads()} Numba threads"
    _plot_tuning_stage(bs_rates, v16_rates, f"Coarse search · {title}", coarse_output)

    print(
        f"Fine tile search near BS={coarse_bs} and L2={coarse_l2}, L1={coarse_l1}",
        flush=True,
    )
    fine_bs = _fine_tile_sizes(coarse_bs, bs_rates)
    fine_outer = _fine_tile_sizes(coarse_l2, (l2 for l2, _ in v16_rates))
    fine_inner = _fine_tile_sizes(coarse_l1, (l1 for _, l1 in v16_rates))
    fine_pairs = [
        (l2, l1)
        for l2 in fine_outer
        for l1 in fine_inner
        if l1 <= l2
    ]
    print(
        f"Fine grid: {len(fine_bs)} V11 and {len(fine_pairs)} V16 configurations "
        "(including reused results)",
        flush=True,
    )
    for bs in fine_bs:
        measure_bs(bs)
    for l2, l1 in fine_pairs:
        measure_v16(l2, l1)
    _plot_tuning_stage(
        {bs: bs_rates[bs] for bs in fine_bs},
        {pair: v16_rates[pair] for pair in fine_pairs},
        f"Fine search · {title}",
        fine_output,
    )

    best_bs = max(bs_rates, key=bs_rates.get)
    best_l2, best_l1 = max(v16_rates, key=v16_rates.get)
    print(f"Best V11: BS={best_bs} ({bs_rates[best_bs]:.3f} GFLOP/s)")
    print(f"Best V16: L2={best_l2}, L1={best_l1} ({v16_rates[best_l2, best_l1]:.3f} GFLOP/s)")
    print(f"Measured {len(bs_rates)} V11 and {len(v16_rates)} V16 configurations")

    _plot_tuning_summary(
        [(f"BS={bs}", bs_rates[bs]) for bs in (BS, coarse_bs, best_bs)],
        [
            (f"L2={l2}, L1={l1}", v16_rates[l2, l1])
            for l2, l1 in ((L2, L1), (coarse_l2, coarse_l1), (best_l2, best_l1))
        ],
        f"Tuning results · {title}",
        output,
    )
    for image_path in (coarse_output, fine_output, output):
        print(f"Saved {image_path}")


def _make_strip_kernel(tile_columns, jam, mask):
    @njit(parallel=True, fastmath=True)
    def kernel(x, c, a, b, upper):
        n, k = x.shape
        width = 64 if tile_columns else n
        for block in prange((n + 63) // 64):
            first = block * 64
            for col in range(first if tile_columns else 0, n, width):
                end = min(col + width, n)
                for i in range(first, min(first + 64, n)):
                    j = col if mask else max(i, col)
                    if jam:
                        while j + 3 < end:
                            s0 = s1 = s2 = s3 = 0.0
                            for l in range(k):
                                v = x[i, l]
                                s0 += v * x[j, l]
                                s1 += v * x[j+1, l]
                                s2 += v * x[j+2, l]
                                s3 += v * x[j+3, l]
                            c[i, j] = a*s0 + b*c[i, j]
                            c[i, j+1] = a*s1 + b*c[i, j+1]
                            c[i, j+2] = a*s2 + b*c[i, j+2]
                            c[i, j+3] = a*s3 + b*c[i, j+3]
                            j += 4
                    for jj in range(j, end):
                        s = 0.0
                        for l in range(k):
                            s += x[i, l] * x[jj, l]
                        old = c[i, jj]
                        if mask:
                            m = float(np.int64(jj >= i))
                            c[i, jj] = m*(a*s + b*old) + (1.0-m)*old
                        else:
                            c[i, jj] = a*s + b*old
    return kernel


def compare_tiling():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((700, 300))
    initial = rng.standard_normal((700, 700))
    expected = reference(x, initial, 1.25, -0.4, True)
    for name, flags in [
        ("1D", (False, False, False)),
        ("1D jam", (False, True, False)),
        ("2D", (True, False, False)),
        ("2D jam", (True, True, False)),
        ("1D mask", (False, False, True)),
    ]:
        rate = _measure_tuning_kernel(
            _make_strip_kernel(*flags), x, initial, expected, 1.25, -0.4, True, (), 9
        )
        print(f"{name:8} {rate:.3f} GFLOP/s")


def render_animations(output):
    """Replay the nine SYRK examples using the presentation's input values."""
    from itertools import product
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    x = np.array([[1, 2, 3, 1], [2, 0, 1, 2], [3, 1, 2, 0],
                  [1, 0, 2, 3], [0, 2, 1, 1], [2, 1, 0, 2]])
    old = np.array([[4, 6, 8, 2, 4, 6], [0, 2, 4, 6, 8, 2],
                    [0, 0, 6, 8, 4, 2], [0, 0, 0, 4, 2, 6],
                    [0, 0, 0, 0, 8, 4], [0, 0, 0, 0, 0, 6]])
    dots = x @ x.T
    new = 2 * dots + old // 2
    active = list(zip(*np.triu_indices(6)))
    off = list(product(range(2), range(2, 4)))
    diag = [(0, 0), (0, 1), (1, 1)]
    ink, teal, gold = "#142f49", "#087265", "#ffcd75"
    path = font_manager.findfont("DejaVu Sans")
    fonts = {s: ImageFont.truetype(path, s) for s in (15, 17, 20, 25)}
    frames = []

    def show(title, lines, rows=(), cols=range(4), focus=(), written=(),
             grid=None, boxes=(), lookup_id=None, headings=("Input X", "Output C")):
        image = Image.new("RGB", (960, 406), "#f7f9fc")
        draw = ImageDraw.Draw(image)

        def text_at(left, top, value, size=17, color=ink, anchor="lm"):
            draw.text((left, top), str(value), font=fonts[size], fill=color, anchor=anchor)

        text_at(28, 34, title, 25)
        text_at(924, 34, f"STEP  {len(frames)+1:02}", 15, teal, "rm")
        draw.line((28, 66, 932, 66), fill="#ccd7e1", width=2)
        matrices = (x, old) if grid is None else grid
        for side, (left, matrix, heading) in enumerate(zip((48, 310), matrices, headings)):
            lookup = side and lookup_id is not None
            text_at(left, 94, heading, 20, teal)
            for j in range(matrix.shape[1]):
                text_at(left+41*j+18, 127, ("ID", "r", "c")[j] if lookup else j, 15, anchor="mm")
            for i, row in enumerate(matrix):
                top = 145+41*i
                if not lookup:
                    text_at(left-17, top+18, i, 15, anchor="mm")
                for j, value in enumerate(row):
                    pos = (i, j)
                    px = left+41*j
                    fill, color = "#dce9f4", ink
                    if grid is not None:
                        if value == -1:
                            value, fill = "", "#e9edf2"
                        elif (matrix[i, 0] == lookup_id if lookup else pos in focus):
                            fill = gold
                    elif left == 48:
                        if i in rows and j in cols:
                            fill = gold
                    elif i > j:
                        value, fill = "", "#e9edf2"
                    elif pos in written:
                        value, fill, color = new[pos], teal, "white"
                    elif pos in focus:
                        fill = gold
                    draw.rounded_rectangle((px, top, px+36, top+36), 5, fill=fill)
                    text_at(px+18, top+18, value, 17, color, "mm")
        for i, j in boxes:
            px, py = 310+41*j, 145+41*i
            draw.rounded_rectangle((px-2, py-2, px+79, py+79), 6, outline=teal, width=2)
        draw.rounded_rectangle((585, 89, 936, 386), 14, fill="#e7f2f0")
        for k, line in enumerate(lines):
            size = 20 if k == 0 else 17
            assert draw.textlength(line, font=fonts[size]) < 320, line
            text_at(603, 124+44*k, line, size, teal if k == 0 else ink)
        frames.append(image)

    def save(name):
        dest = output / f"syrk_{name}.gif"
        frames[0].save(dest, save_all=True, append_images=frames[1:],
                       duration=[1550]*(len(frames)-1)+[3000], loop=0)
        print(f"Saved {dest}")
        frames.clear()

    title = "SYRK    /    One pair of rows, one output"
    show(title, ["Select C[0,1]", "Read rows 0 and 1 of X.", "The old value is 6."],
         [0, 1], focus=[(0, 1)])
    products = x[0] * x[1]
    for l in range(4):
        show(title, [f"Column {l}", f"{x[0,l]} × {x[1,l]} = {products[l]}",
                     " + ".join(map(str, products[:l+1])) + f" = {sum(products[:l+1])}"],
             [0, 1], [l], [(0, 1)])
    show(title, ["Scale and write once", "2 × 7 + ½ × 6 = 17", "C[1,0] stays untouched."],
         written=[(0, 1)])
    show(title, ["Complete the triangle", "6 + 5 + 4 + 3 + 2 + 1", "21 updated entries",
                 "15 untouched entries"], written=active)
    save("update")

    for width, name, title in [(2, "v07", "V07    /    Two slices of K"),
                               (1, "v08", "V08    /    One continuous scan")]:
        show(title, ["Select tile (0,1)", "C[0,2] starts at 8.",
                     "Two blocks of length 2" if width == 2 else "One loop of length 4"],
             [0, 2], focus=[(0, 2)], boxes=[(0, 2)])
        sums = x[0]*x[2]
        for start in range(0, 4, width):
            end = start + width
            show(title, ["C[0,2] in tile (0,1)",
                         f"lb = {start}" if width == 2 else f"l = {start}",
                         " + ".join(map(str, sums[start:end])) + f" = {sum(sums[start:end])}",
                         f"Running sum = {sum(sums[:end])}", "No store yet."],
                 [0, 2], range(start, end), [(0, 2)], boxes=[(0, 2)])
        show(title, ["Write C[0,2]", "3 + 2 + 6 + 0 = 11", "2 × 11 + ½ × 8 = 26"],
             written=[(0, 2)], boxes=[(0, 2)])
        save(name)

    def tasks(b):
        ids = np.full((b, b), -1)
        ids[np.triu_indices(b)] = np.arange(b*(b+1)//2)
        return ids

    ids = tasks(3)
    by_row = np.where(ids < 0, -1, np.arange(3)[:, None])
    for r in range(3):
        show("V09    /    Split block rows into independent tasks",
             [f"Block row {r}", f"V08    {3-r} tiles in one task" if r < 2 else "V08    One tile in this task",
              f"V09 assigns IDs {list(map(int, ids[r,r:]))}.",
              f"Useful dots in row {r} = {11-4*r}", "Three rows become six tasks."],
             grid=(by_row, ids), focus=[(r, c) for c in range(r, 3)],
             headings=("V08   /   row ID", "V09   /   task ID"))
    save("v09")

    title = "V10    /    Multiply full-width panels"
    for cells, j in [(off, 2), (diag, 0)]:
        tmp = dots[:2, j:j+2]
        show(title, [f"Tile (0,{j//2})", "Left panel   X[0:2, :]",
                     f"Right panel  X[{j}:{j+2}, :]", "Each panel spans all of K."],
             [0, 1, j, j+1], focus=cells, boxes=[(0, j)])
        show(title, ["Dense temporary", *[str(list(map(int, row))) for row in tmp],
                     "All four dots are useful." if j else "Discard tmp[1,0] = 7."],
             [0, 1, j, j+1], focus=cells, boxes=[(0, j)])
        show(title, ["Write selected entries", "C ← 2 × tmp + ½ × C",
                     f"{len(cells)} stores from four dots."], written=cells, boxes=[(0, j)])
    save("v10")

    title = "V11    /    Separate the diagonal"
    show(title, ["V10    Dense product", "15     7", "  7     9",
                 "The lower 7 is unused."], [0, 1], focus=diag, boxes=[(0, 0)])
    for count in range(1, 4):
        i, j = diag[count-1]
        show(title, ["V11    Triangular dots", f"Compute C[{i},{j}] = {new[i,j]}",
                     f"{count} of 3 valid entries", "Skip the lower dot entirely."],
             [i, j], written=diag[:count], boxes=[(0, 0)])
    show(title, ["Off the diagonal", "All four entries are active.", "Keep the dense dot."],
         range(4), focus=off, written=diag, boxes=[(0, 2)])
    save("v11")

    title = "V13    /    One task, four subtiles"
    show(title, ["Outer tile (0,1)", "L2 = 2 gives one 2 × 2 task.",
                 "L1 = 1 gives four subtiles."], range(4), focus=off, boxes=[(0, 2)])
    for q, (i, j) in enumerate(off):
        show(title, [f"Subtile {q+1} of 4", f"Rows {i} and {j} span all four columns.",
                     f"dot = {dots[i,j]}", f"C[{i},{j}] = {new[i,j]}", "The same worker continues."],
             [i, j], written=off[:q+1], boxes=[(0, 2)])
    save("v13")

    for b, t in [(4, 3), (4, 7), (5, 7)]:
        r, c = np.triu_indices(b)
        show("V14    /    Precompute the task coordinates",
             [f"B = {b}    /    task {t}", f"task_row[{t}] = {r[t]}", f"task_col[{t}] = {c[t]}",
              "The same ID can move when", "the grid size changes."],
             grid=(tasks(b), np.column_stack((np.arange(len(r)), r, c))[t-2:t+3]),
             lookup_id=t, headings=("Task IDs", "Lookup excerpt"), focus=[(r[t], c[t])])
    save("v14")

    title = "V16    /    Four outputs share one input"
    group = [(0, j) for j in range(1, 5)]
    partial = np.cumsum(x[1:5]*x[0], axis=1)
    for l in range(4):
        show(title, [f"Reuse X[0,{l}] = {x[0,l]}", *[
            f"s{q}   +   {x[0,l]} × {x[q+1,l]}    →    {partial[q,l]}" for q in range(4)]],
            range(5), [l], group)
    show(title, ["Store the four results", "Dots      7   11   10    8",
                 "Old C     6    8    2    4", "New C   17   26   21   18",
                 "Handle remaining dots singly."], written=group)
    show(title, ["Actual upper loop at i = 0", "The first group begins at j = 0.",
                 "Columns 0–3 share a scan.", "Columns 4 and 5 form the tail."],
         focus=[(0, 4), (0, 5)], written=[(0, j) for j in range(4)])
    show(title, ["Row 0 is complete", "Each tail dot uses all of K.",
                 "Every entry was written once."], written=[(0, j) for j in range(6)])
    save("v16")


def compare_roofline(out, image):
    from itertools import product
    from time import perf_counter
    from numba import get_num_threads, threading_layer
    from threadpoolctl import ThreadpoolController

    sys.path.insert(0, str(ROOT / "demos"))
    import run_roofline as bart

    pools = ThreadpoolController().select(user_api="blas")
    backends = {lib["internal_api"] for lib in pools.info()}
    if not backends:
        raise RuntimeError("No controllable BLAS library detected by threadpoolctl")
    backend = "/".join(sorted(backends))
    print("Detected BLAS libraries:", backend)
    sizes = (250, 500, 1000, 2000)
    out.mkdir(parents=True, exist_ok=True)
    machine = bart.rl.load_machine(out)
    roofs = bart.rl.build_roofs(machine)
    threads = get_num_threads()
    results = []
    extra_points = []
    for n, k in [*product(sizes, repeat=2), (700, 300)]:
        rng = np.random.default_rng(42)
        x = rng.standard_normal((n, k))
        initial = rng.standard_normal((n, n))
        c = initial.copy()
        expected = reference(x, initial, 1.25, -.4, True)
        lookup = prepare_triangular_task_lookup(n)
        methods = (v16_diagonal_multioutput.__name__, v17_blas_dsyrk.__name__)
        samples = {method: [] for method in methods}

        def invoke(method):
            syrk(x, c, 1.25, -.4, method=method, task_lookup=lookup)

        # Keep the thread pool stable throughout each timed batch.
        for batch in range(3):
            for method in (methods if batch % 2 == 0 else methods[::-1]):
                limit = 1 if method == methods[0] else threads
                with pools.limit(limits=limit):
                    if any(lib["num_threads"] != limit for lib in pools.info()):
                        raise RuntimeError(f"BLAS cannot use {limit} threads. Try a smaller NUMBA_NUM_THREADS.")
                    for _ in range(3):
                        np.copyto(c, initial)
                        invoke(method)
                    np.testing.assert_allclose(c, expected, rtol=1e-5, atol=1e-5)
                    for _ in range(5):
                        start = perf_counter()
                        np.copyto(c, initial)
                        invoke(method)
                        samples[method].append(perf_counter() - start)

        rows = []
        for method, timings in samples.items():
            seconds = median(timings)
            rows.append(dict(name=method, gflops=n*(n+1)*k/seconds/1e9, elapsed=seconds,
                             correct=True, parallel=True, python=False, numba=method == methods[0]))
        run = dict(kernel="syrk", n=n, globals={"K": k}, rows=rows, threading_layer=threading_layer())
        res = bart.analyze(run, roofs)
        for point, name, family in zip(res["points"], ("V16", "V17"), (16, 17), strict=True):
            point.update(name=f"{name} {n} × {k}", family=family, N=n, K=k)
        print(n, k, [round(point["P"], 2) for point in res["points"]], flush=True)
        if (n, k) == (700, 300):
            extra_points = res["points"]
        else:
            results.append(res)
    points = [p for res in results for p in res["points"]]
    notes = [
        f"V16: Numba parallel, BLAS capped at 1 thread. V17: SciPy / {backend} with the same total thread budget.",
        "Median of 15 calls per method, including output reset and V17 layout copies. Bytes use Bart's ideal-reuse estimate.",
        bart.rl.roof_source_note(roofs),
    ]
    fig = bart.rl.roofline_figure(points, roofs,
        f"SYRK Roofline · V16 vs V17 {backend} ({threads}-thread budget)",
        f"{machine['cpu']} · {threads} threads · Numba {threading_layer()}", notes, theme=bart.THEME)
    image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image, dpi=300, facecolor=fig.get_facecolor())
    fig.savefig(out / "v16_v17_roofline.svg", facecolor=fig.get_facecolor())
    print(f"Saved {image}")
    bart.rl.write_csv(points + extra_points, out / "v16_v17_roofline.csv",
                      cpu=machine["cpu"], extra=[("N", "N"), ("K", "K")])


def _plot_benchmark(names, gflops_vals, title, img_path):
    plt.figure(figsize=(16, 6))
    bars = plt.bar(names, gflops_vals, color="skyblue", edgecolor="navy")

    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + (0.02 * max(gflops_vals)),
            f"{yval:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.ylabel("GFLOP/s (Higher is better)")
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.yscale("log")
    # Keep the smallest bars and labels visible on the log scale.
    plt.ylim(min(gflops_vals) / 2, max(gflops_vals) * 1.6)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    # save the plot as a PNG file
    plt.savefig(img_path, dpi=300)

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="FP64 SYRK benchmark",
        epilog="Example: python benchmarks/syrk_numba_bench.py 700 300 doc/syrk_numba_bench_700_300.png",
    )
    modes = parser.add_mutually_exclusive_group()
    for flag, help_text in [
        ("test", "run correctness checks"),
        ("compare", "compare 1D/2D tiling, jamming and masking"),
        ("animate", "render the nine SYRK walkthroughs as GIFs"),
        ("roofline", "compare V16 and DSYRK using equal thread budgets"),
        ("tune", "search BS and L2/L1 sizes"),
    ]:
        modes.add_argument("--" + flag, action="store_true", help=help_text)
    parser.add_argument("n", type=int, nargs="?", default=700)
    parser.add_argument("k", type=int, nargs="?", default=300)
    parser.add_argument("alpha", type=float, nargs="?", default=1.25)
    parser.add_argument("beta", type=float, nargs="?", default=-0.4)
    parser.add_argument("trans", type=str.upper, choices="NTC", nargs="?", default="N")
    parser.add_argument("uplo", type=str.upper, choices="UL", nargs="?", default="U")
    parser.add_argument("--image", type=Path, help="PNG path, also accepted as the final argument")
    parser.add_argument("--out", type=Path, help="output directory (plots default to the current directory)")
    # Accept a trailing PNG after N, N K, or the full BLAS argument list.
    argv = sys.argv[1:]
    if (argv and not argv[-1].startswith("-") and argv[-1].lower().endswith(".png")
            and (len(argv) == 1 or argv[-2] not in ("--out", "--image"))):
        argv.insert(-1, "--image")
    args = parser.parse_args(argv)
    if args.n < 1 or args.k < 1:
        parser.error("N and K must be positive")
    if args.test:
        return test_all()
    if args.compare:
        return compare_tiling()
    plot_dir = args.out or Path.cwd()
    data_dir = args.out or Path("build/syrk")
    if args.animate:
        data_dir.mkdir(parents=True, exist_ok=True)
        return render_animations(data_dir)
    if args.roofline:
        return compare_roofline(data_dir, args.image or plot_dir / "v16_v17_roofline.png")

    prefix = "syrk_tile_tuning" if args.tune else "syrk_benchmark"
    img_path = args.image or plot_dir / f"{prefix}_N{args.n}_K{args.k}.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    if args.tune:
        return tune_tiles(args.n, args.k, args.alpha, args.beta, args.trans, args.uplo, img_path)

    benchmark_data = run_benchmark((args.n, args.k), args.alpha, args.beta, args.trans, args.uplo)
    print(f"N={args.n} K={args.k} TRANS={args.trans} UPLO={args.uplo} (V00 capped at 128 x 128)")
    print(f"{'Method':33} {'GFLOP/s':>12}    Check")
    for name, gflops, _, correct in benchmark_data:
        print(f"{name:33} {gflops:12.3f}    {'PASS' if correct else 'FAIL'}")
    if not all(row[3] for row in benchmark_data):
        raise AssertionError("SYRK reference check failed")

    _plot_benchmark(
        [row[0] for row in benchmark_data],
        [row[1] for row in benchmark_data],
        f"Numba SYRK Benchmark Performance (N={args.n}, K={args.k})",
        img_path,
    )
    print(f"Saved {img_path}")


if __name__ == "__main__":
    main()
