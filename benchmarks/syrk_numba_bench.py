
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
        samples.append((time.perf_counter() - start) * 1000)
    return median(samples)


def _plot_tuning_results(sizes, times, inner, outer, grid, title, output):
    fig, (bar, heat) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    bars = bar.bar([str(size) for size in sizes], times, color="#337a9c")
    bars[int(np.argmin(times))].set_color("#1a5846")
    bar.bar_label(bars, fmt="%.2f", padding=3)
    bar.set_ylim(0, max(times) * 1.2)
    bar.set(xlabel="BS", ylabel="Median kernel time (ms)", title="V11 block size")

    image = heat.imshow(grid, cmap="Blues_r", aspect="auto")
    heat.set_xticks(range(len(inner)), labels=inner)
    heat.set_yticks(range(len(outer)), labels=outer)
    heat.set(xlabel="L1", ylabel="L2", title="V16 two-level tiling (ms)")
    best = np.unravel_index(np.nanargmin(grid), grid.shape)
    for row, col in np.ndindex(grid.shape):
        elapsed = grid[row, col]
        if not np.isfinite(elapsed):
            continue
        label = f"{elapsed:.2f}" + ("\nbest" if (row, col) == best else "")
        color = "white" if image.norm(elapsed) < 0.4 else "black"
        heat.text(col, row, label, ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(image, ax=heat, label="Median kernel time (ms)")
    fig.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_tuning_stage(bs_times, v16_times, title, output):
    sizes = sorted(bs_times)
    times = [bs_times[bs] for bs in sizes]
    outer = sorted({l2 for l2, _ in v16_times})
    inner = sorted({l1 for _, l1 in v16_times})
    grid = np.array([[v16_times.get((l2, l1), np.nan) for l1 in inner] for l2 in outer])
    _plot_tuning_results(sizes, times, inner, outer, grid, title, output)


def _plot_tuning_summary(v11, v16, title, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for ax, name, results in zip(axes, ("V11", "V16"), (v11, v16)):
        configs, times = zip(*results)
        bars = ax.bar(range(3), times, color=["#8b9baa", "#337a9c", "#1a5846"])
        ax.bar_label(bars, fmt="%.3f ms", padding=3)
        ax.set_xticks(
            range(3),
            [f"{stage}\n{config}" for stage, config in zip(
                ("Default", "Coarse best", "Final best"), configs
            )],
        )
        ax.set_title(name)
    axes[0].set_ylabel("Median kernel time (ms)")
    axes[0].set_ylim(0, 1.25 * max(t for _, t in (*v11, *v16)))
    fig.suptitle(title)
    fig.savefig(output, dpi=180)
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

    bs_times = {}
    v16_times = {}
    task_lookups = {}

    def measure_bs(bs):
        if bs < 8 or bs in bs_times:
            return
        kernel = njit(parallel=True, fastmath=True)(
            _specialize_tuning_kernel(v11_diagonal_fastpath.py_func, BS=bs)
        )
        elapsed = _measure_tuning_kernel(
            kernel, X, C_initial, expected, alpha, beta, upper, (), reps
        )
        bs_times[bs] = elapsed
        print(f"V11 BS={bs:>3}: {elapsed:.3f} ms  PASS", flush=True)

    def measure_v16(l2, l1):
        if not 8 <= l1 <= l2 or (l2, l1) in v16_times:
            return
        if l2 not in task_lookups:
            build_lookup = _specialize_tuning_kernel(prepare_triangular_task_lookup, L2=l2)
            task_lookups[l2] = build_lookup(n)
        kernel = njit(parallel=True, fastmath=True)(
            _specialize_tuning_kernel(v16_diagonal_multioutput.py_func, L1=l1, L2=l2)
        )
        elapsed = _measure_tuning_kernel(
            kernel, X, C_initial, expected, alpha, beta, upper, task_lookups[l2], reps
        )
        v16_times[l2, l1] = elapsed
        print(f"V16 L2={l2:>3}, L1={l1:>3}: {elapsed:.3f} ms  PASS", flush=True)

    print("Coarse tile search", flush=True)
    for bs in sorted({8, 16, 32, 64, 128, 256, 512, BS}):
        measure_bs(bs)
    for l2 in sorted({16, 32, 64, 128, 256, L2}):
        for l1 in sorted({16, 32, 64, 128, l2, L1}):
            measure_v16(l2, l1)

    coarse_bs = min(bs_times, key=bs_times.get)
    coarse_l2, coarse_l1 = min(v16_times, key=v16_times.get)
    output = Path(output)
    coarse_output = output.with_stem(f"{output.stem}_coarse")
    fine_output = output.with_stem(f"{output.stem}_fine")
    title = f"SYRK · N={n}, K={k} · {get_num_threads()} Numba threads"
    _plot_tuning_stage(bs_times, v16_times, f"Coarse search · {title}", coarse_output)

    print(
        f"Fine tile search near BS={coarse_bs} and L2={coarse_l2}, L1={coarse_l1}",
        flush=True,
    )
    fine_bs = _fine_tile_sizes(coarse_bs, bs_times)
    fine_outer = _fine_tile_sizes(coarse_l2, (l2 for l2, _ in v16_times))
    fine_inner = _fine_tile_sizes(coarse_l1, (l1 for _, l1 in v16_times))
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
        {bs: bs_times[bs] for bs in fine_bs},
        {pair: v16_times[pair] for pair in fine_pairs},
        f"Fine search · {title}",
        fine_output,
    )

    best_bs = min(bs_times, key=bs_times.get)
    best_l2, best_l1 = min(v16_times, key=v16_times.get)
    print(f"Best V11: BS={best_bs} ({bs_times[best_bs]:.3f} ms)")
    print(f"Best V16: L2={best_l2}, L1={best_l1} ({v16_times[best_l2, best_l1]:.3f} ms)")
    print(f"Measured {len(bs_times)} V11 and {len(v16_times)} V16 configurations")

    _plot_tuning_summary(
        [(f"BS={bs}", bs_times[bs]) for bs in (BS, coarse_bs, best_bs)],
        [
            (f"L2={l2}, L1={l1}", v16_times[l2, l1])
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
        ms = _measure_tuning_kernel(
            _make_strip_kernel(*flags), x, initial, expected, 1.25, -0.4, True, (), 9
        )
        print(f"{name:8} {ms:.3f} ms")


def render_animation(output):
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    def frame(step):
        image = Image.new("RGB", (880, 416), "#f8fafc")
        draw = ImageDraw.Draw(image)
        ink, teal, gold = "#162b49", "#08766e", "#ffcf77"

        def label(x, y, value, size=18, color=ink, anchor="lm"):
            draw.text((x, y), str(value), font=ImageFont.truetype(font, size),
                      fill=color, anchor=anchor)

        def cell(x, y, value, fill, color=ink):
            draw.rounded_rectangle((x, y, x+34, y+34), 5, fill=fill)
            label(x+17, y+17, value, color=color, anchor="mm")

        title = ("Map the three active tiles", "Accumulate four dots together",
                 "Write the first four outputs")
        phase = 0 if step < 3 else 1 if step < 7 else 2
        label(32, 36, f"0{phase+1}    {title[phase]}", 26)
        label(32, 83, "C    /    upper triangle", color=teal)
        for i in range(8):
            for j in range(8):
                task = i//4 + j//4
                value, fill, color = "", "#e7ebf1", ink
                if j >= i:
                    value, fill = task, "#d3e6f1"
                    if phase == 0 and task == step:
                        fill, color = teal, "white"
                    if phase and i == 0 and j < 4:
                        value, fill = ("s"+str(j), gold) if phase == 1 else (result[j], gold)
                cell(32+37*j+5*(j//4), 104+37*i+5*(i//4), value, fill, color)

        if phase == 0:
            label(396, 122, "Task ID")
            label(503, 122, "Tile (row, column)")
            label(752, 122, "Dots")
            for t, (r, c) in enumerate([(0, 0), (0, 1), (1, 1)]):
                y = 170 + 52*t
                cell(398, y-17, t, gold if step == t else "#d3e6f1")
                label(555, y, (r, c))
                label(762, y, 10 if r == c else 16)
            label(396, 354, "Gray cells keep their original values.", color=teal)
        else:
            count = min(step-2, 4)
            label(396, 83, "X    /    rows 0 to 3", color=teal)
            label(675, 83, "Partial sums", color=teal)
            for j, row in enumerate(rows):
                y = 104 + 45*j
                for l, x in enumerate(row):
                    cell(396+46*l, y, x, gold if l == count-1 else "#d3e6f1")
                label(675, y+17, f"s{j} = {sum(x*y for x,y in zip(rows[0][:count], row))}")
            if phase == 1:
                label(396, 319, f"Column {count} of 4", 21)
                label(396, 360, f"Multiply each highlighted entry by {rows[0][count-1]}.")
            else:
                label(396, 319, "Each original entry is 6.", 21)
                label(396, 360, "C[0, j] = 2 × s[j] + 0.5 × 6")
        return image


    font = font_manager.findfont("DejaVu Sans")
    rows = [(1, 2, 3, 1), (2, 0, 1, 2), (3, 1, 2, 0), (1, 0, 2, 3)]
    result = [2*sum(x*y for x, y in zip(rows[0], row)) + 3 for row in rows]
    frames = [frame(step) for step in range(8)]
    frames[0].save(output, save_all=True, append_images=frames[1:],
                   duration=[1300]*3 + [1100]*4 + [2600], loop=0)


def compare_roofline(out):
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
    bart.rl.save_figure(fig, out, "v16_v17_roofline")
    bart.rl.write_csv(points + extra_points, out / "v16_v17_roofline.csv",
                      cpu=machine["cpu"], extra=[("N", "N"), ("K", "K")])



def main():
    parser = argparse.ArgumentParser(description="FP64 SYRK benchmark")
    modes = parser.add_mutually_exclusive_group()
    for flag, help_text in [
        ("test", "run correctness checks"),
        ("compare", "compare 1D/2D tiling, jamming and masking"),
        ("animate", "render the triangular schedule as a GIF"),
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
    parser.add_argument("image", type=Path, nargs="?", help="benchmark or tuning plot path")
    parser.add_argument("--out", type=Path, default=Path("build/syrk"), help="output directory")
    args = parser.parse_args()
    if args.n < 1 or args.k < 1:
        parser.error("N and K must be positive")
    if args.test:
        return test_all()
    if args.compare:
        return compare_tiling()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.animate:
        return render_animation(args.out / "syrk.gif")
    if args.roofline:
        return compare_roofline(args.out)

    prefix = "syrk_tile_tuning" if args.tune else "syrk_benchmark"
    img_path = args.image or args.out / f"{prefix}_N{args.n}_K{args.k}.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    if args.tune:
        return tune_tiles(args.n, args.k, args.alpha, args.beta, args.trans, args.uplo, img_path)

    benchmark_data = run_benchmark((args.n, args.k), args.alpha, args.beta, args.trans, args.uplo)
    print(f"N={args.n} K={args.k} TRANS={args.trans} UPLO={args.uplo} (V00 capped at 128 x 128)")
    print(f"{'Method':33} {'GFLOP/s':>12} {'ms':>12}    Check")
    for name, gflops, elapsed, correct in benchmark_data:
        print(f"{name:33} {gflops:12.3f} {elapsed*1000:12.3f}    {'PASS' if correct else 'FAIL'}")
    if not all(row[3] for row in benchmark_data):
        raise AssertionError("SYRK reference check failed")

    # Plotting Output
    names = [row[0] for row in benchmark_data]
    gflops_vals = [row[1] for row in benchmark_data]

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
    plt.title(f"Numba SYRK Benchmark Performance (N={args.n}, K={args.k})")
    plt.xticks(rotation=45, ha="right")
    plt.yscale("log")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    # save the plot as a PNG file
    plt.savefig(img_path, dpi=300)

    plt.close()
    print(f"Saved {img_path}")


if __name__ == "__main__":
    main()
