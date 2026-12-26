# SYRK optimization from row pairs to triangular tasks

On the original Ryzen 7 5800H, V16 reached **65.08 GFLOP/s** and OpenBLAS DSYRK reached **47.27 GFLOP/s** at N = 1000 and K = 500. Each ran in a separate process with a 16-thread budget. That gives V16 a 1.38× advantage for this shape. The [Roofline comparison](#roofline-and-the-openblas-comparison) shows how the ordering changes with input shape.

In the eight-thread follow-up at 700 × 300, exchanging the two outer loops changed throughput by less than 1%. Redistributing the same 64 × 64 output tiles from block rows to individual triangular tasks raised throughput from **63.33 to 103.59 GFLOP/s**. The example below shows where that extra parallel work comes from.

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

### Follow one entry through the update

All nine animations use zero-based indices. The numerical examples use **α = 2 and β = ½** so that the arithmetic is easy to follow. Each animation starts from the same input. Gold marks the current selection, green marks completed stores and gray marks entries outside the requested triangle. The dots below stand for preserved data.

```text
        X                       C before the update
     l = 0 1 2 3                  j = 0 1 2 3 4 5
i = 0    1 2 3 1             i = 0    4 6 8 2 4 6
    1    2 0 1 2                 1    · 2 4 6 8 2
    2    3 1 2 0                 2    · · 6 8 4 2
    3    1 0 2 3                 3    · · · 4 2 6
    4    0 2 1 1                 4    · · · · 8 4
    5    2 1 0 2                 5    · · · · · 6
```

![Rows 0 and 1 contribute four products, then C[0,1] changes from 6 to 17](syrk/syrk_update.gif)

To update **C[0,1]**, take rows 0 and 1 of X. Matching columns produce `1×2, 2×0, 3×1, 1×2`. The running sum goes from 2 to 2 to 5 to 7. Only after the last column do we read the old entry and write `2×7 + ½×6 = 17`. The mirrored location C[1,0] keeps its original contents. Repeating this for the six rows gives 6 + 5 + 4 + 3 + 2 + 1 = **21 stores**.

### One stage or three?

A **single-stage** implementation accumulates the entire dot and immediately applies α and β. A **three-stage** formulation can first scale the active triangle by β, then form the product, then add its scaled entries. It exposes a dense matrix multiply but needs storage for the product if materialized. V02's reduction-outer orders fold the last two stages together by accumulating directly into scaled C. V10 limits the product temporary to a tile. V16 uses a single pass on diagonal entries and a tile temporary elsewhere. In every case β applies exactly once.

## Reading the measurements

All performance figures use **effective GFLOP/s**, where higher is better. Each of the N(N+1)/2 active entries needs K multiply-adds. Counting two FLOPs per multiply-add gives `N(N+1)K / (seconds per call × 10⁹)`. At 1000 × 500 this counts 500.5 million FLOPs per call. Extra work on discarded entries earns no credit.

| Experiment | Processor | Parallel budget | What is measured |
|---|---|---:|---|
| Original presentation | Ryzen 7 5800H, 8 cores, 16 hardware threads | 16 | V01–V16 sweep, separate-process DSYRK comparison, tuning and paired Roofline runs |
| Follow-up measurements | Ryzen 5 7500F, Windows | 8 | Per-variant tables at 700 × 300, tiling controls, tuning and paired Roofline runs |

The 5800H uses x86-64 AVX2/FMA with 32 KiB L1 data cache and 512 KiB L2 per core, plus 16 MiB shared L3, as reported by `lscpu` in the original experiment. Its Roofline, full sweep and isolated comparison were collected separately. The GFLOP/s values from these runs can differ even for the same dimensions.

The [benchmark](../../benchmarks/syrk_numba_bench.py) uses FP64, seed 42, α = 1.25, β = −0.4, `TRANS=N` and `UPLO=U`. Sections 1–3 use the follow-up run. Unless otherwise specified, throughput uses the mean duration of nine warmed calls, including resetting C and calling the public wrapper. BLAS uses one thread in this sweep. V00 runs Python on a capped 128 × 128 input and is excluded from direct comparisons.

[V17](../../benchmarks/syrk_numba_bench.py#L673) calls SciPy's double-precision **DSYRK**. The wrapper first resolves X = op(A), so DSYRK takes `trans=0`, with `lower=0` for upper and `lower=1` for lower. It converts X and C to Fortran layout and copies the result back. The benchmark checks each implementation against this reference. The Roofline section compares equal thread budgets separately.

## 1. Keep the reduction contiguous

| Version | Loop order or change | GFLOP/s |
|---|---|---:|
| V01 | Compiled scalar baseline | 3.54 |
| V02 | i j l | 3.51 |
| V02 | j i l | 3.49 |
| V02 | i l j | 3.42 |
| V02 | l i j | 3.09 |
| V02 | l j i | 2.34 |
| V02 | j l i | 2.16 |
| V03 | Four partial sums along l | 8.87 |
| V04 | V03 with fastmath | 15.60 |
| V05 | Original reduction with fastmath | 25.10 |

Swapping i and j preserves two contiguous reads along l and a single store per dot. It changes the order of those stores, but each store follows 300 multiply-adds. Moving l outward changes much more. With j innermost, successive X[j,l] values are 300 doubles apart. With i innermost, C[i,j] is strided too. Both forms repeatedly update C.

V01 compiles the scalar loop with `@njit`. V02 tests all six permutations, including the V01 order as a control. In the i–l–j case the kernel scales the selected triangle by β first, then reuses `α × X[i,l]` across j.

V03 breaks a long dependency chain into four shorter ones. It combines the four sums and processes any remaining terms individually. V04 keeps that structure and enables `fastmath=True`. V05 lets the compiler reassociate the reduction and choose how to vectorize it. The manually unrolled V04 was slower here. Reassociation can change rounding, so the checks use tolerances for active entries.

## 2. Give each worker independent outputs

| Version | Parallel unit | GFLOP/s |
|---|---|---:|
| V06 i | One row | 73.24 |
| V06 j | One column | 72.43 |
| V06 l | One reduction split across workers | 0.19 |
| V07 | Block row, K in chunks | 5.78 |
| V08 | Block row, full K | 63.33 |
| V09 | One active tile, full K | 103.59 |

A worker assigned row i can write adjacent entries without synchronizing with other workers. A worker assigned column j also owns complete dots, but the stores are strided. The two rates differ by about 1%. Splitting l instead requires combining partial sums for each of 245,350 short dots. At K = 300 the cost of coordinating those reductions dominates.

### V07 and V08 change how a dot is traversed

Both versions assign whole block rows to workers. Fix output tile (0,1) in a grid of 2 × 2 tiles. Its first entry, C[0,2], pairs rows 0 and 2. The tile coordinates count blocks, so column block 1 begins at column 2.

**V07 splits K into two slices.** Watch the gold cells move in pairs while the outline of the output tile stays fixed.

![V07 keeps tile (0,1) fixed and moves from the first two columns of X to the last two](syrk/syrk_v07.gif)

| Reduction slice | Products | Contribution | Running sum |
|---|---|---:|---:|
| l = 0, 1 | 1×3 + 2×1 | 5 | 5 |
| l = 2, 3 | 3×2 + 1×0 | 6 | 11 |

The accumulator lives outside the slice loop. V07 writes `2×11 + ½×8 = 26` once. Applying β after each slice would rescale the first contribution as well as the original C.

**V08 removes the slice loop.** The input rows and destination stay the same.

![V08 scans four consecutive columns and writes the same value 26](syrk/syrk_v08.gif)

The running sums are now 3, 5, 11 and 11. For the benchmark's K = 300 and BS = 64, V07 enters five chunks per dot, including a final chunk of 44 terms. Each chunk still belongs to one output, so the extra boundaries do not arrange reuse across outputs. V08 gives the compiler a single contiguous reduction. Throughput rose from 5.78 to 63.33 GFLOP/s. The measurements isolate the loop change but do not separate loop overhead from changes in generated vector instructions.

### V09 turns two block loops into one triangular loop

![V08 groups tiles by block row. V09 assigns six distinct IDs to the same cells](syrk/syrk_v09.gif)

The two grids now show **task IDs**, not numerical entries of C. With three block rows, the left grid groups the work as 3, 2 and 1 tiles. On the right, the first row becomes tasks 0–2, the second becomes 3–4 and the last becomes 5. A worker can now take tile (0,2) independently of (0,0).

Counting tiles alone understates the imbalance. With 2 × 2 tiles, a diagonal tile contains three useful entries and an off-diagonal tile contains four. The original block rows therefore cost **11, 7 and 3 dots**. The six flat tasks cost **3, 4, 4, 3, 4 and 3 dots**. Both lists sum to 21. The benefit comes from distributing the same work in smaller units.

At N = 1000, the presentation used 16 block rows and 136 tile tasks. At N = 700 the same rule gives a smaller grid. With B = ceil(N/64) = 11, the first block row owns 11 tiles and the last owns one. V09 collapses the two block indices into **66 independent tasks**. For four block rows the same numbering looks like this.

```text
0  1  2  3
   4  5  6
      7  8
         9
```

Row r starts at task `r*(2*B-r+1)//2`. V09 inverts this prefix with a square root and offsets into the row. Lower storage swaps the two coordinates. Each task owns its stores. Diagonal and edge tiles still cost less than full tiles.

Here “nonzero” means structurally active. A valid dot can equal zero and still require scaling C. At scalar granularity the same mapping with B = N enumerates exactly the active entries. V09 uses tiles to amortize indexing. This transformation is loop collapse. The fusion in V16 combines several reduction loops into one.

### One-dimensional strips, two-dimensional tiles and loop jamming

The tiling comparison keeps the same 64-row parallel tasks in every case. A 1D strip sweeps all remaining columns. A 2D tile limits the sweep to 64 columns before moving to the next panel. This can reuse rows of X across several i values, at the cost of more boundaries. Both differ from flattening the **schedule** in V09.

| Layout | Single dot (GFLOP/s) | Four outputs jammed (GFLOP/s) |
|---|---:|---:|
| 1D row strips | 62.78 | 68.82 |
| 2D output tiles | 66.01 | 75.84 |

The first control run used the median of nine kernel calls at 700 × 300, excluding reset. Jamming increased 1D throughput by 9.6%, enough to beat plain 2D tiling. A repeat with the same thread budget showed the reverse ordering within each layout. Plain and jammed strips reached 73.27 and 62.67 GFLOP/s, while plain and jammed tiles reached 83.09 and 75.70 GFLOP/s. These runs show that the benefit of jamming varies. Both favored 2D over 1D at the same unroll setting.

Unroll-and-jam groups four adjacent j values and fuses their l loops. Each X[i,l] now feeds four accumulators. This gives a 1D strip reuse without a second tile loop. A short scalar tail handles the last zero to three columns. Four accumulators also require more registers, and the gain depends on how well the compiler already vectorizes a single dot.

The 1D zero-mask control reached **50.09 GFLOP/s** versus 62.78 GFLOP/s with triangular bounds in the first run. The repeat reached 50.41 GFLOP/s with masking. The mask experiment computes all 490,000 dots and writes `m*(α*s + β*old) + (1-m)*old` with m = 1 for i ≤ j and 0 otherwise. This removes the triangular bound but still evaluates a comparison and nearly doubles the arithmetic. Multiplying just the product by zero would incorrectly scale inactive entries. Even the full blend can propagate NaNs through zero multiplication. The test uses finite random data.

## 3. Specialize the tile computation

| Version | Change | GFLOP/s |
|---|---|---:|
| V10 | Full-K matrix product for every active tile | 114.66 |
| V11 | Scalar dots on diagonal tiles | 138.08 |
| V12 | Copy C tiles in and out | 130.48 |
| V13 | Subdivide off-diagonal tiles starting from V11 | 136.47 |
| V14 | Look up task coordinates | 145.71 |
| V15 | Select upper or lower once | 142.49 |
| V16 | Jam four diagonal outputs | 145.78 |

### V10 computes a dense product inside each tile

![V10 multiplies two panels for tile (0,1), then repeats on the diagonal and discards the lower dot](syrk/syrk_v10.gif)

The first half follows the same tile as V07 and V08. A single call to `np.dot(X[0:2, :], X[2:4, :].T)` produces four dots. The upper-left entry is the familiar 11. Keeping K intact lets a dense matrix multiplication reuse input data across the four outputs.

```text
X[0:2]       X[2:4] transposed      tmp        old C       2 × tmp + ½ × old C
             [3  1]
[1 2 3 1]    [1  0]                [11 10]    [8 2]       [26 21]
[2 0 1 2] ×  [2  2]              = [ 8 10]    [4 6]       [18 23]
             [0  3]
```

In the second half both panels use rows 0 and 1. The dense result is `[[15, 7], [7, 9]]`. V10 uses only the top row and bottom-right entry. The discarded 7 costs a full K-term reduction even though the store is suppressed.

### V11 and V12 separate arithmetic from copying

![V11 computes three valid diagonal entries and keeps the full product for an off-diagonal tile](syrk/syrk_v11.gif)

V11 tests the tile coordinates once. When they match, the first row starts at j = 0 and the second at j = 1 in this example. The three writes give **32, 17 and 19**. When the coordinates differ, every entry of an active tile is valid and V11 retains the dense path.

At side length 64 this avoids `64×63/2 = 2,016` of 4,096 dots per complete diagonal tile. Only diagonal tiles benefit. Throughput rose from 114.66 to 138.08 GFLOP/s. V12 then tested a different question by copying C into a temporary, updating it and copying it back. This added traffic and reduced throughput to 130.48 GFLOP/s. V13 starts from V11's direct stores.

### V13 separates the size of a task from the size of a product

![V13 keeps one outer tile scheduled while visiting four one-entry subtiles](syrk/syrk_v13.gif)

The outline marks the task owned by one worker. With L2 = 2 and L1 = 1, that worker visits (0,2), (0,3), (1,2) and (1,3) in order. Each highlighted pair of rows still spans all four columns of X. The resulting values **26, 21, 18 and 23** match V10.

An outer tile of side L2 needs `ceil(L2/L1)²` dense calls when fully populated and off the diagonal. Smaller inner tiles shrink the temporary but increase the number of calls. The benchmark defaults have L1 = L2 = 64, so each complete off-diagonal task makes just one call. This explains why comparing the defaults alone says little about the value of subdivision.

### V14 moves task-coordinate calculation into preprocessing

![Task 7 moves from tile (2,2) to (1,3) when the grid grows from four to five block rows](syrk/syrk_v14.gif)

Read the highlighted cell on the left, then find the same ID in the lookup excerpt on the right. For B = 4, row starts are 0, 4, 7 and 9. Task 3 is the last tile in row 0, and task 7 starts row 2. Adding a fifth block row lengthens the earlier rows. Their starts become 0, 5, 9, 12 and 14, so task 7 now lies two positions into row 1.

| Block rows B | Task t | task_row[t] | task_col[t] | Lower-triangle tile |
|---:|---:|---:|---:|---|
| 4 | 3 | 0 | 3 | (3,0) |
| 4 | 7 | 2 | 2 | (2,2) |
| 5 | 7 | 1 | 3 | (3,1) |

V14 builds two int64 arrays in row order. At N = 700 and L2 = 64 the 66 pairs occupy 1,056 bytes. The benchmark reuses this table across timed calls. A standalone call without a supplied table pays for construction. A change in the number of block rows requires a new table. Changing K alone leaves it valid.

### V15 hoists the triangle choice

V14 chooses `(r,c)` or `(c,r)` inside every task. V15 tests UPLO once before entering one of two parallel loops. A lower-triangle call can reuse the upper table by exchanging the coordinates. The test for a diagonal tile remains because it depends on the current task. V15 reached 142.49 GFLOP/s versus 145.71 GFLOP/s for V14, so removing the repeated choice did not improve this run.

### V16 shares one input across four outputs

![Four running sums consume the same highlighted element of row 0 and finish at 17, 26, 21 and 18 after scaling](syrk/syrk_v16.gif)

The animation uses one 6 × 6 diagonal tile and follows C[0,1] through C[0,4]. At l = 2, the shared value is X[0,2] = 3. Multiplying it by 1, 2, 2 and 1 adds **3, 6, 6 and 3** to four different sums. Read the table down a column to follow one dot, or across a row to see the work of one loop iteration.

| Step | C[0,1] | C[0,2] | C[0,3] | C[0,4] |
|---|---:|---:|---:|---:|
| After l = 0 | 2 | 3 | 1 | 0 |
| After l = 1 | 2 | 5 | 1 | 4 |
| After l = 2 | 5 | 11 | 7 | 7 |
| After l = 3 | 7 | 11 | 10 | 8 |
| Original C | 6 | 8 | 2 | 4 |
| Final C | 17 | 26 | 21 | 18 |

The illustration starts at j = 1 so that all four partner rows differ from row 0. The upper-triangle kernel starts at j = i. On this six-column row it groups columns 0–3, then handles 4 and 5 individually. The grouping changes which dots share a scan, while each dot keeps the same operands.

V16 applies this loop only within diagonal tiles. V03 used four accumulators for four parts of **one** dot and had to add them together. V16 keeps four **independent** dots and writes four entries.

```python
s0 = s1 = s2 = s3 = 0.0
for l in range(k):
    xi = X[i, l]
    s0 += xi * X[j, l]
    s1 += xi * X[j + 1, l]
    s2 += xi * X[j + 2, l]
    s3 += xi * X[j + 3, l]
```

At N = 700 the ten full diagonal tiles and the final 60 × 60 tile contain `10×2,080 + 1,830 = 22,630` active entries, only 9.2% of the total. Some of those entries are scalar tails. The remaining 222,720 entries use the unchanged dense path. This limits how much the four-output loop can affect overall throughput, which rose from 142.49 to 145.78 GFLOP/s.

## V01–V16 at 1000 × 500 on the original machine

![Effective throughput across all sixteen versions on the Ryzen 7 5800H](syrk/throughput_5800h.png)

The chart uses the original median measurements. V02 and V06 show the highest-throughput variant of each family. **V13 led at 73.37 GFLOP/s**. V16 reached 71.69 GFLOP/s, about 32.4× V01. V14 and V16 differed by just 0.02 GFLOP/s. Jamming recovered the drop to 47.49 GFLOP/s after UPLO hoisting.

The last column measures the change in throughput from the preceding row. V13 branches from V11 in the implementation. Against that parent, V13 gained 53.1%. Each version links to its implementation.

| Source | Change | GFLOP/s | Gain vs. preceding row |
|---|---|---:|---:|
| [V01](../../benchmarks/syrk_numba_bench.py#L53) | Compile the scalar reduction | 2.210 | — |
| [V02](../../benchmarks/syrk_numba_bench.py#L69) | Best loop order (i, j, l) | 2.207 | -0.12% |
| [V03](../../benchmarks/syrk_numba_bench.py#L150) | Unroll the reduction by four | 5.831 | +164.19% |
| [V04](../../benchmarks/syrk_numba_bench.py#L171) | Add fastmath to V03 | 6.596 | +13.12% |
| [V05](../../benchmarks/syrk_numba_bench.py#L194) | Use fastmath on the original loop | 12.508 | +89.63% |
| [V06](../../benchmarks/syrk_numba_bench.py#L208) | Best parallel axis | 44.863 | +258.68% |
| [V07](../../benchmarks/syrk_numba_bench.py#L244) | Block the output and K | 39.599 | -11.73% |
| [V08](../../benchmarks/syrk_numba_bench.py#L268) | Scan the full K dimension | 56.267 | +42.09% |
| [V09](../../benchmarks/syrk_numba_bench.py#L306) | Flatten the tile tasks | 63.777 | +13.35% |
| [V10](../../benchmarks/syrk_numba_bench.py#L330) | Use a dense tile product | 59.135 | -7.28% |
| [V11](../../benchmarks/syrk_numba_bench.py#L352) | Specialize diagonal tiles | 47.928 | -18.95% |
| [V12](../../benchmarks/syrk_numba_bench.py#L382) | Copy C into a temporary | 54.842 | +14.43% |
| [V13](../../benchmarks/syrk_numba_bench.py#L423) | Subdivide off-diagonal tiles | 73.368 | +33.78% |
| [V14](../../benchmarks/syrk_numba_bench.py#L478) | Look up coordinates | 71.673 | -2.31% |
| [V15](../../benchmarks/syrk_numba_bench.py#L517) | Hoist UPLO | 47.489 | -33.74% |
| [V16](../../benchmarks/syrk_numba_bench.py#L582) | Jam four diagonal outputs | 71.690 | +50.96% |

The results also show why a single shape can be misleading. V09, V10 and V11 reached 63.78, 59.14 and 47.93 GFLOP/s in the full sweep. A separate run of those three versions at the same shape gave approximately 54.17, 61.56 and 63.11 GFLOP/s. Across the original 16 shapes, V11 beat V10 on ten. Avoiding redundant diagonal dots saves arithmetic, but the relative cost of scalar reductions and dense BLAS calls varies.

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

### Original tuning run on the 5800H

![Sixteen-thread coarse tuning sweep for V11 and V16 in effective GFLOP/s](syrk/tuning_5800h.png)

The original sweep at 1000 × 500 selected BS = 64 for V11 and L2 = L1 = 64 for V16. Both reached approximately **147.2 GFLOP/s** in the kernel-only test, converted from the rounded measurements shown in the presentation. The left panel varies BS. In the right panel, each line holds L1 fixed while L2 changes. The star marks the best sampled pair. The two panels use the same throughput unit.

### Eight-thread follow-up on the 7500F

![Coarse tile search with a peak at BS 32 and L2 and L1 both 32](syrk/syrk_tile_tuning_N1000_K500_coarse.png)

The coarse pass selected BS = 32 for V11 and (L2, L1) = (32, 32) for V16. The fine pass then sampled widths from 16 through 64 in steps of eight.

![Fine tile search showing peaks at width 40 for both kernels](syrk/syrk_tile_tuning_N1000_K500_fine.png)

Across both passes, 11 distinct V11 configurations and 37 V16 configurations passed the reference and inactive-triangle checks. V11 peaked at BS = 40 and V16 at (40, 40). In both machines' winning V16 configurations the inner and outer widths matched, so subdivision provided no advantage at the best sampled point.

![Default, coarse and fine throughput for the two kernels at 1000 by 500](syrk/syrk_tile_tuning_N1000_K500.png)

| Kernel | Default (GFLOP/s) | Coarse best (GFLOP/s) | Final best (GFLOP/s) |
|---|---:|---:|---:|
| V11 | 173.18 | 198.53 | 207.76 |
| V16 | 193.99 | 198.22 | 206.22 |

The follow-up tuning plots use the recorded medians converted to GFLOP/s. The benchmark defaults remain 64. These are kernel-only results. The Roofline run includes the wrapper and output reset and uses the defaults.

### Applying a SwiftPack schedule

The scheduler in the [SwiftPack demo](../../demos/syrk_scheduler_demo.py) returns a single transformation for the outer row loop.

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

For N = 32 it generates two complete strips. For N = 37 it must stop after five rows in the third strip. The demo checks both triangles against a dense NumPy product and verifies that inactive entries are unchanged. This isolates automatic 1D tiling. The benchmark implements the flat task list and four-output reduction manually.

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

The axes are loop order, fastmath, parallel position, BS, L1, L2 and coordinate lookup. Here k denotes the reduction index l. The original SwiftPack search rewrote one upper-triangle kernel. BS defined the task tile, and L2 and L1 subdivided it. Parallel placement was serial, along the outer block axis or one task per tile. The allocator either used direct traversal or coordinate arithmetic (off), or built and used a coordinate table (on). This search included table construction in each measured call, unlike the V14 sweep.

### Ten highest-throughput schedules at 513 × 127

The original search tested all 864 configurations against NumPy. All passed. Each row uses the median of seven calls. All ten used tile parallelism and fastmath.

| Rank | Order | BS | L1 | L2 | Allocator | GFLOP/s |
|---:|---|---:|---:|---:|---|---:|
| 1 | ijk | 32 | 16 | 32 | On | 36.971 |
| 2 | jik | 32 | 16 | 32 | Off | 35.949 |
| 3 | ijk | 32 | 32 | 64 | Off | 35.655 |
| 4 | ijk | 32 | 16 | 64 | On | 35.381 |
| 5 | ijk | 64 | 16 | 64 | Off | 35.347 |
| 6 | jik | 32 | 16 | 64 | Off | 35.153 |
| 7 | ijk | 64 | 32 | 64 | Off | 34.844 |
| 8 | jik | 32 | 32 | 32 | Off | 34.468 |
| 9 | ijk | 32 | 16 | 32 | Off | 34.394 |
| 10 | jik | 64 | 16 | 64 | On | 34.154 |

Ranks 1 and 9 differ only in the allocator. Lookup improved throughput by 7.5% for that pair, including its setup cost. Seven of the ten highest-throughput schedules used direct traversal or coordinate arithmetic, so the winning pair alone does not justify enabling lookup everywhere.

The rankings come from slide 24 of the original presentation (`presentation/syrk/syrk_presentation_final.pptx` at commit `eec79b2`). The enumeration above reproduces the 432 matched pairs. The demo illustrates one row-tiling schedule, and the tile search measures tile sizes for V11 and V16.

## Roofline and the OpenBLAS comparison

Count a multiply-add as two FLOPs and omit the final scaling. Useful work is `F = N(N+1)K`. The repository's ideal-reuse model charges one read of X and approximately one read and one write of half of C, or `B = 8N(K+N)` bytes. The intensity is `I = F/B`, and the DRAM roof is `min(peak GFLOP/s, bandwidth in GB/s × I)`.

### Original 16-thread run

![Original 5800H Roofline with 16 input shapes for each implementation](syrk/roofline_5800h.png)

The original Roofline uses the same ideal traffic estimate for both methods. With a measured peak near 262 GFLOP/s and DRAM bandwidth of 24.8 GB/s, the ridge is about 10.6 FLOP/byte. V16 reached 90.2 GFLOP/s at 250 × 250. V17 reached 77.9 GFLOP/s at 2000 × 2000. Both include resetting C. The isolated 65.08 and 47.27 GFLOP/s comparison at the start of this report came from separate processes, outside this grid.

### Eight-thread follow-up

![Roofline for V16 and OpenBLAS DSYRK across 16 input shapes with eight threads](syrk/v16_v17_roofline.png)

The horizontal axis shows useful work per byte. The vertical axis shows measured throughput. For each input shape, the two implementations share the same modeled intensity, so their vertical separation gives the performance difference. The bars on the right show the percentage of the modeled roof reached by each run.

The measured peak of 355.1 GFLOP/s and bandwidth of 50.8 GB/s meet at **6.99 FLOP/byte**. At 1000 × 500 the ideal intensity is 41.71 FLOP/byte. V16 delivered 134.79 GFLOP/s (38% of peak) and V17 delivered 63.62. Increasing K to 2000 at the same N reversed the ordering, with 103.65 for V16 and 108.05 for V17. Longer rows increase the panel footprint even as ideal intensity rises. These measurements include wrapper costs and use the default tiles.

| N × K | FLOP/byte | V16 GFLOP/s | V17 GFLOP/s | Roof GFLOP/s |
|---|---:|---:|---:|---:|
| 250 × 250 | 15.69 | 98.29 | 45.38 | 355.1 |
| 1000 × 500 | 41.71 | 134.79 | 63.62 | 355.1 |
| 1000 × 2000 | 83.42 | 103.65 | 108.05 | 355.1 |
| 2000 × 1000 | 83.38 | 162.08 | 92.46 | 355.1 |

The Roofline comparison checks the OpenBLAS thread setting before each batch. V16 uses eight Numba workers with single-threaded BLAS calls. V17 uses eight OpenBLAS threads. Each point uses the median of 15 calls across three batches, including C reset and layout copies. The plotted grid crosses N and K in {250, 500, 1000, 2000}. The ideal byte count excludes reset, layout copies, packing and repeated panel loads. A point to the right of the ridge alone cannot establish that the measured kernel saturates the compute units.

## How to run

From the repository root, install the dependencies and run the benchmark with N = 700 and K = 300.

```sh
python -m pip install -r requirements.txt
python benchmarks/syrk_numba_bench.py 700 300 doc/syrk_numba_bench_700_300.png
```

The final PNG path is optional. Without it, the benchmark saves `syrk_benchmark_N700_K300.png` in the current directory. Tuning adds `_coarse` and `_fine` to the summary filename for the two search plots.

Only `--roofline` requires `threadpoolctl`. Install it with `python -m pip install threadpoolctl`. It sets and verifies BLAS thread limits so both methods use the same thread budget. V16 parallelizes tiles with Numba and uses one BLAS thread per tile. V17 gives the full thread budget to BLAS.

| Task | Command |
|---|---|
| Check correctness | `python benchmarks/syrk_numba_bench.py --test` |
| Compare tiling strategies | `python benchmarks/syrk_numba_bench.py --compare` |
| Tune tile sizes | `python benchmarks/syrk_numba_bench.py --tune 1000 500 doc/syrk_tuning_1000_500.png` |
| Generate the Roofline plot | `python benchmarks/syrk_numba_bench.py --roofline doc/syrk_roofline.png` |
| Run the SwiftPack scheduler demo | `python demos/syrk_scheduler_demo.py` |
