"""Compare V16 and V17 with equal thread budgets using Bart's roofline renderer."""

from ctypes import CDLL, c_int
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

from syrk_v16_roofline import ROOT, SIZES, bart, bench
from numba import get_num_threads, threading_layer
import numpy as np
import scipy


def main():
    out = ROOT / "presentation/syrk/v16_roofline"
    machine = bart.rl.load_machine(out)
    roofs = bart.rl.build_roofs(machine)
    threads = get_num_threads()
    library, = (Path(scipy.__file__).resolve().parents[1] / "scipy.libs").glob("*openblas*.so")
    blas = CDLL(str(library))
    set_threads = blas.scipy_openblas_set_num_threads
    set_threads.argtypes = [c_int]
    set_threads.restype = None
    results = []
    reference = []
    for n, k in [*product(SIZES, repeat=2), (700, 300)]:
        rng = np.random.default_rng(42)
        x = rng.standard_normal((n, k))
        initial = rng.standard_normal((n, n))
        c = initial.copy()
        expected = bench.reference(x, initial, 1.25, -.4, True)
        lookup = bench.prepare_triangular_task_lookup(n)
        methods = (bench.v16_diagonal_multioutput.__name__, bench.v17_blas_dsyrk.__name__)
        samples = {method: [] for method in methods}

        def invoke(method):
            bench.syrk(x, c, 1.25, -.4, method=method, task_lookup=lookup)

        # Keep the thread pool stable throughout each timed batch.
        for batch in range(3):
            for method in (methods if batch % 2 == 0 else methods[::-1]):
                limit = 1 if method == methods[0] else threads
                set_threads(limit)
                assert blas.scipy_openblas_get_num_threads() == limit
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
            reference = res["points"]
        else:
            results.append(res)
    points = [p for res in results for p in res["points"]]
    report = dict(results=results, roofs=roofs, machine=machine)
    notes = [
        "V16: Numba parallel, BLAS capped at 1 thread. V17: SciPy / OpenBLAS with the same total thread budget.",
        "Median of 15 calls per method, including output reset and V17 layout copies. Bytes use Bart's ideal-reuse estimate.",
        bart.rl.roof_source_note(roofs),
    ]
    fig = bart.rl.roofline_figure(points, roofs,
        f"SYRK Roofline · V16 vs V17 OpenBLAS ({threads}-thread budget)",
        bart._subtitle(report, []), notes, theme=bart.THEME)
    bart.rl.save_figure(fig, out, "v16_v17_roofline")
    bart.rl.write_csv(points + reference, out / "v16_v17_roofline.csv",
                      cpu=machine["cpu"], extra=[("N", "N"), ("K", "K")])


if __name__ == "__main__":
    main()
