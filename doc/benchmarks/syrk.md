# SYRK optimization from row pairs to triangular tasks

At N = 700 and K = 300, exchanging the two outer loops changed the runtime by 0.21 ms out of 42 ms. Changing **what a worker owns** had a larger effect. With the same 64 × 64 output tiles and the same scalar dot product, switching from block rows to individual triangular tiles reduced runtime from 2.325 to 1.421 ms.

## What SYRK computes

For a real N × K matrix X, SYRK updates one triangle of C. With upper storage, each pair of rows contributes once.

```python
for i in range(n):
    for j in range(i, n):
        s = 0.0
        for l in range(k):
            s += X[i, l] * X[j, l]
        C[i, j] = alpha * s + beta * C[i, j]
```

A general GEMM can multiply two unrelated matrices. Here the second operand is Xᵀ, so exchanging the two rows gives the same dot product. A dense GEMM for XXᵀ computes N² dots. SYRK needs only N(N+1)/2. The opposite triangle of C may contain unrelated data and must stay untouched, even when β is zero. Mirroring the result would violate that contract.

The animation follows one diagonal tile. The numbers in C initially identify tasks. The first two rows of X give `1×2 + 2×0 + 3×1 + 1×2 = 7`. With α = 2, β = 0.5 and old C[0,1] = 6, the new value is **17**. Three neighboring outputs share the same scan of row 0.

Run `python benchmarks/syrk_numba_bench.py --animate` to generate `build/syrk/syrk.gif`. The three stages in the animation are task assignment, accumulation and writeback.

| Output | After l = 0 | After l = 1 | After l = 2 | After l = 3 | New C |
|---|---:|---:|---:|---:|---:|
| C[0,0] | 1 | 5 | 14 | 15 | 33 |
| C[0,1] | 2 | 2 | 5 | 7 | 17 |
| C[0,2] | 3 | 5 | 11 | 11 | 25 |
| C[0,3] | 1 | 1 | 7 | 10 | 23 |

A **single-stage** implementation accumulates the entire dot and immediately applies α and β. A **three-stage** formulation can first scale the active triangle by β, then form the product, then add its scaled entries. It exposes a dense matrix multiply but needs storage for the product if materialized. V02's reduction-outer orders fold the last two stages together by accumulating directly into scaled C. V10 limits the product temporary to a tile. V16 uses a single pass on diagonal entries and a tile temporary elsewhere. In every case β applies exactly once.

## Reading the measurements

The [benchmark](../../benchmarks/syrk_numba_bench.py) uses FP64, seed 42, α = 1.25, β = −0.4, `TRANS=N` and `UPLO=U`. The following tables use a Ryzen 5 7500F on Windows with eight Numba threads and one BLAS thread. They report the mean of nine warmed calls at 700 × 300, including resetting C and calling the public wrapper. V00 runs Python on a capped 128 × 128 input, so its elapsed time cannot serve as a speedup denominator here.

V17 calls SciPy's double-precision **DSYRK**. The wrapper first resolves X = op(A), so DSYRK takes `trans=0`, with `lower=0` for upper and `lower=1` for lower. It converts X and C to Fortran layout and copies the result back. The benchmark checks each implementation against this reference. The Roofline section compares equal thread budgets separately.

## 1. Keep the reduction contiguous

| Version | Loop order or change | Mean ms |
|---|---|---:|
| V01 | Compiled scalar baseline | 41.571 |
| V02 | i j l | 41.986 |
| V02 | j i l | 42.195 |
| V02 | i l j | 43.033 |
| V02 | l i j | 47.716 |
| V02 | l j i | 62.913 |
| V02 | j l i | 68.110 |
| V03 | Four partial sums along l | 16.589 |
| V04 | V03 with fastmath | 9.436 |
| V05 | Original reduction with fastmath | 5.864 |

Swapping i and j preserves two contiguous reads along l and a single store per dot. It changes the order of those stores, but each store follows 300 multiply-adds. Moving l outward changes much more. With j innermost, successive X[j,l] values are 300 doubles apart. With i innermost, C[i,j] is strided too. Both forms repeatedly update C.

V03 breaks a long dependency chain into four shorter ones. V05 lets the compiler reassociate the reduction and choose how to vectorize it. The manually unrolled V04 was slower here. Reassociation can change rounding, so the checks use tolerances for active entries.

## 2. Give each worker independent outputs

| Version | Parallel unit | Mean ms |
|---|---|---:|
| V06 i | One row | 2.010 |
| V06 j | One column | 2.033 |
| V06 l | One reduction split across workers | 777.651 |
| V07 | Block row, K in chunks | 25.449 |
| V08 | Block row, full K | 2.325 |
| V09 | One active tile, full K | 1.421 |

Rows provide contiguous stores. Columns provide independent outputs too, with strided stores. The two times are close. Parallelizing l requires coordinating partial sums for each of 245,350 short dots. That overhead dominates at K = 300. V07 also fragments each dot into chunks without sharing a chunk across outputs. V08 removes those extra loop boundaries.

### From two loops to one triangular loop

With B = ceil(N/64) = 11, the first block row owns 11 tiles and the last owns one. V09 collapses the two block indices into **66 independent tasks**. For four block rows the same numbering looks like this.

```text
0  1  2  3
   4  5  6
      7  8
         9
```

Row r starts at task `r*(2*B-r+1)//2`. V09 inverts this prefix with a square root and offsets into the row. Lower storage swaps the two coordinates. Each task owns its stores. Diagonal and edge tiles still cost less than full tiles.

Here “nonzero” means structurally active. A valid dot can equal zero and still require scaling C. At scalar granularity the same mapping with B = N enumerates exactly the active entries. V09 uses tiles to amortize indexing. This transformation is loop collapse. The fusion in V16 combines several reduction loops into one.

### One-dimensional strips, two-dimensional tiles and loop jamming

The `--compare` experiment keeps the same 64-row parallel tasks in every case. A 1D strip sweeps all remaining columns. A 2D tile limits the sweep to 64 columns before moving to the next panel. This can reuse rows of X across several i values, at the cost of more boundaries. Both differ from flattening the **schedule** in V09.

| Layout | One dot at a time | Four outputs jammed |
|---|---:|---:|
| 1D row strips | 2.345 ms | 2.139 ms |
| 2D output tiles | 2.230 ms | 1.941 ms |

These are median kernel times over nine calls at 700 × 300, excluding reset. Jamming cut the 1D time by 8.8%, enough to beat plain 2D tiling. Combining 2D tiling with jamming gave the shortest time.

Unroll-and-jam groups four adjacent j values and fuses their l loops. Each X[i,l] now feeds four accumulators. This gives a 1D strip reuse without a second tile loop. A short scalar tail handles the last zero to three columns. Four accumulators also require more registers, and the gain depends on how well the compiler already vectorizes a single dot.

The 1D zero-mask control took **2.939 ms** versus 2.345 ms with triangular bounds. The mask experiment computes all 490,000 dots and writes `m*(α*s + β*old) + (1-m)*old` with m = 1 for i ≤ j and 0 otherwise. This removes the triangular bound but still evaluates a comparison and nearly doubles the arithmetic. Multiplying just the product by zero would incorrectly scale inactive entries. Even the full blend can propagate NaNs through zero multiplication. The test uses finite random data.

## 3. Specialize the tile computation

| Version | Change | Mean ms |
|---|---|---:|
| V10 | Full-K matrix product for every active tile | 1.284 |
| V11 | Scalar dots on diagonal tiles | 1.066 |
| V12 | Copy C tiles in and out | 1.128 |
| V13 | Subdivide off-diagonal tiles starting from V11 | 1.079 |
| V14 | Look up task coordinates | 1.010 |
| V15 | Select upper or lower once | 1.033 |
| V16 | Jam four diagonal outputs | 1.010 |

Off the diagonal, every entry of an active tile is useful. V10 feeds two full-width panels to `np.dot`. On a 64 × 64 diagonal tile that computes 4,096 dots to keep 2,080. V11 computes only the useful dots there. V12 adds a copy of C and loses some of the gain. V13 returns to direct updates. Its default `L1 = L2 = 64` leaves one subtile per full tile, so this run cannot establish a benefit from subdivision.

V14 preprocesses the triangular coordinates into two int64 arrays. The table occupies 16 bytes per task and can be reused for fixed N and L2. The benchmark builds it before timing. A standalone call without a supplied table pays that cost. V15 hoists the UPLO conditional outside `prange`, leaving the diagonal test inside. Removing a branch gave no measurable advantage in this run.

V16 applies the four-output loop only on diagonal tiles. Its inner loop is equivalent to the following excerpt for a complete group.

```python
s0 = s1 = s2 = s3 = 0.0
for l in range(k):
    xi = X[i, l]
    s0 += xi * X[j, l]
    s1 += xi * X[j + 1, l]
    s2 += xi * X[j + 2, l]
    s3 += xi * X[j + 3, l]
```

The small change from V15 to V16 is consistent with the limited scope of this optimization. Most output entries still use the off-diagonal path.

## Choosing tile sizes

For a square off-diagonal subtile of side t, two FP64 panels and one temporary require about `8*(2*t*K + t*t)` bytes before C and BLAS packing. At K = 500 this is 258 KiB for t = 32 and 532 KiB for t = 64. Smaller tiles reduce this footprint but increase calls. Larger outer tiles also leave fewer tasks. L1 and L2 name **tile dimensions**, not measured cache capacities.

The tuner specializes V11 for BS and V16 for (L2, L1). It clones the Python function with candidate constants in its globals, then compiles a fresh kernel. Each L2 gets a matching task table.

```python
candidate = _specialize_tuning_kernel(
    v16_diagonal_multioutput.py_func, L2=l2, L1=l1
)
kernel = njit(parallel=True, fastmath=True)(candidate)
```

The coarse search tests BS from 8 through 512 in powers of two. L2 ranges from 16 through 256, and L1 takes 16, 32, 64, 128 or L2, keeping L1 ≤ L2. The fine search samples between the winning size's neighbors in multiples of eight, reusing measured points. Compilation, table construction and resetting C are outside the nine-sample median. Each candidate must pass both the numerical and untouched-triangle checks.

At 1000 × 500, the tuner measured 11 V11 and 64 V16 configurations. V11 improved from 3.041 ms at BS = 64 to 2.494 ms at BS = 40. V16 improved from 2.687 ms at (64, 64) to 2.319 ms at (128, 128). The fine pass retained the coarse V16 winner. Equal sizes mean that splitting the off-diagonal tile again did not help the winning configuration. The benchmark defaults remain 64.

The `--tune 1000 500` command generates a summary plot and separate coarse and fine grids. Lower times are better.

| Kernel | Default (ms) | Coarse best (ms) | Final best (ms) |
|---|---:|---:|---:|
| V11 | 3.041 | 2.635 | 2.494 |
| V16 | 2.687 | 2.319 | 2.319 |

### Applying a SwiftPack schedule

Run `python demos/syrk_scheduler_demo.py`. The scheduler returns a single transformation for the outer row loop.

```python
class SyrkRowTilingScheduler(Scheduler):
    def __init__(self, tile_size):
        self.tile_size = tile_size

    def schedule(self, tree):
        return [(LoopTiling, {"target_loop": "i", "tile_size": self.tile_size})]

tiled_syrk = swiftpack(
    syrk_scalar, scheduler=SyrkRowTilingScheduler(16), parallel=False
)
```

The pipeline should print `APPLIED successfully`. For N = 32 it generates two complete strips. For N = 37 it must stop after five rows in the third strip. The demo checks both triangles against a dense NumPy product and verifies that inactive entries are unchanged. This isolates automatic 1D tiling. The benchmark implements the flat task list and four-output reduction manually.

### Enumerating the scheduler space

Pair each schedule with and without a coordinate table. The following enumeration counts the possibilities independently of the input size.

```python
from itertools import permutations, product

space = list(product(
    permutations("ijk"), (False, True), ("serial", "outer", "tile"),
    (32, 64, 128), (16, 32), (32, 64), (False, True)
))
assert len(space) == 864
assert len({config[:-1] for config in space}) == 432
```

The axes are loop order, fastmath, parallel position, BS, L1, L2 and coordinate lookup. Here k denotes the reduction index l. This counts 864 possible schedules. The measured tile sweep above varies only the tile dimensions.

## Roofline and the OpenBLAS comparison

Count a multiply-add as two FLOPs and omit the final scaling. Useful work is `F = N(N+1)K`. The repository's ideal-reuse model charges one read of X and approximately one read and one write of half of C, or `B = 8N(K+N)` bytes. The intensity is `I = F/B`, and the DRAM roof is `min(peak GFLOP/s, bandwidth in GB/s × I)`.

The measured peak of 355.1 GFLOP/s and bandwidth of 50.8 GB/s meet at **6.99 FLOP/byte**. At 1000 × 500 the ideal intensity is 41.71 FLOP/byte. V16 delivered 134.79 GFLOP/s (38% of peak) and V17 delivered 63.62. Increasing K to 2000 at the same N reversed the ordering, with 103.65 for V16 and 108.05 for V17. Longer rows increase the panel footprint even as ideal intensity rises. These measurements include wrapper costs and use the default tiles.

| N × K | FLOP/byte | V16 GFLOP/s | V17 GFLOP/s | Roof GFLOP/s |
|---|---:|---:|---:|---:|
| 250 × 250 | 15.69 | 98.29 | 45.38 | 355.1 |
| 1000 × 500 | 41.71 | 134.79 | 63.62 | 355.1 |
| 1000 × 2000 | 83.42 | 103.65 | 108.05 | 355.1 |
| 2000 × 1000 | 83.38 | 162.08 | 92.46 | 355.1 |

The `--roofline` comparison checks the OpenBLAS thread setting before each batch. V16 uses eight Numba workers with single-threaded BLAS calls. V17 uses eight OpenBLAS threads. Each point uses the median of 15 calls across three batches, including C reset and layout copies. The plotted grid crosses N and K in {250, 500, 1000, 2000}. The CSV also includes 700 × 300. The ideal byte count excludes reset, layout copies, packing and repeated panel loads. A point to the right of the ridge alone cannot establish that the measured kernel saturates the compute units.

## Reproduce on a Linux server

Use the full SwiftPack checkout. The [scheduler demo](../../demos/syrk_scheduler_demo.py) applies SwiftPack transformations. The [benchmark](../../benchmarks/syrk_numba_bench.py) runs the hand-written kernels and generates the figures. The demo imports the repository's `src/swiftpack` and the Roofline mode uses its existing `demos/run_roofline.py` and `demos/roofline.py`. Neither needs an editable installation. Run these commands from the repository root with Python 3.11 or newer and compatible NumPy, SciPy and Numba wheels.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt threadpoolctl
syrk=benchmarks/syrk_numba_bench.py
python demos/syrk_scheduler_demo.py
python "$syrk" --test
python "$syrk" 700 300
python "$syrk" --compare
python "$syrk" --animate
python "$syrk" --tune 1000 500
python "$syrk" --roofline
```

For Slurm, request the CPU count on one task, for example `srun --ntasks=1 --cpus-per-task=8 python benchmarks/syrk_numba_bench.py 700 300`. The benchmark defaults to at most eight Numba workers. It caps `NUMBA_NUM_THREADS` at the affinity and Slurm limits, using one worker for a Slurm job without an explicit CPU count. Use a fresh `--out` directory when changing thread budgets to avoid reusing cached machine measurements.

The script uses the headless Agg backend and writes under `build/syrk` by default. Pass `--out "$SCRATCH/syrk"` on systems with a read-only checkout and a writable scratch directory. The animation, tuning plots and Roofline figures are generated on demand. The Roofline command prints the detected BLAS backend and writes `v16_v17_roofline.svg`, PNG and CSV. Check for `openblas` before comparing with the reference measurements. Only that mode requires `threadpoolctl`.

The reported run used Python 3.13.14, NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1, llvmlite 0.50.0, Matplotlib 3.11.2 and Pillow 13.0.0. Timings vary with CPU, BLAS and thread allocation. The benchmark prints milliseconds. The test suite checks both triangles and input orientations, including partial tiles. It skips Python above N = 33 and the parallel reduction above N = 1. The main benchmark checks every timed variant.
