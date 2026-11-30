"""Compare selected SYRK baselines across input sizes using fixed tile settings."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

if __name__ == "__main__":
    available_cpus = getattr(os, "process_cpu_count", os.cpu_count)
    os.environ["NUMBA_NUM_THREADS"] = str(available_cpus() or 1)

import syrk_numba_bench as bench  # Configure BLAS threads before NumPy loads.
import matplotlib.pyplot as plt
import numpy as np
from numba import get_num_threads


METHODS = (
    ("V01 · Numba naive", "v01_numba"),
    (f"V16 · L2/L1={bench.L2}/{bench.L1}", "v16_diagonal_multioutput"),
    ("V17 · SciPy OpenBLAS DSYRK", "v17_blas_dsyrk"),
)
DEFAULT_SIZES = [(n, n // 2) for n in (128, 256, 384, 512, 768, 1000, 1536, 2048)]


def parse_size(value):
    try:
        n, k = map(int, value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("use N x K without spaces, e.g. 1000x500") from None
    if n < 1 or k < 1:
        raise argparse.ArgumentTypeError("N and K must be positive")
    return n, k


def measure_size(n, k, reps, methods):
    alpha, beta = 1.25, -0.4
    rng = np.random.RandomState(42)
    X = rng.standard_normal((n, k))
    initial = rng.standard_normal((n, n))
    C = initial.copy()
    expected = bench.reference(X, initial, alpha, beta, True)
    inactive = np.tril_indices(n, -1)
    lookup = bench.prepare_triangular_task_lookup(n)
    results = []

    for _, method in methods:
        np.copyto(C, initial)
        bench.syrk(X, C, alpha, beta, method=method, task_lookup=lookup)
        np.testing.assert_allclose(C, expected, rtol=1e-5, atol=1e-5, err_msg=method)
        np.testing.assert_array_equal(C[inactive], initial[inactive], err_msg=method)

        # Match the ordinary benchmark: time the reset and public SYRK call.
        start = perf_counter()
        for _ in range(reps):
            C[:, :] = initial
            bench.syrk(X, C, alpha, beta, method=method, task_lookup=lookup)
        seconds = (perf_counter() - start) / reps
        gflops = n * (n + 1) * k / seconds / 1e9
        results.append((seconds * 1000, gflops))
    return results


def measure_openblas(sizes, reps, threads):
    # Load SciPy's BLAS with its own thread budget before importing the benchmark,
    # whose module-level settings keep BLAS single-threaded for the Numba runs.
    worker = """
import json
import sys
from scipy.linalg.blas import dsyrk
from syrk_scaling import METHODS, measure_size

sizes, reps = json.loads(sys.argv[1])
print(json.dumps([measure_size(n, k, reps, METHODS[-1:])[0] for n, k in sizes]))
"""
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads))
    completed = subprocess.run(
        [sys.executable, "-c", worker, json.dumps([sizes, reps])],
        cwd=Path(__file__).resolve().parent,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return json.loads(completed.stdout)


def plot_scaling(sizes, results, threads, output):
    fig, (runtime, throughput) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    x = range(len(sizes))
    for index, (label, _) in enumerate(METHODS):
        milliseconds, gflops = zip(*(rows[index] for rows in results))
        runtime.plot(x, milliseconds, marker="o", label=label)
        throughput.plot(x, gflops, marker="o")

    labels = [f"{n}×{k}" for n, k in sizes]
    for ax in (runtime, throughput):
        ax.set_xticks(x, labels, rotation=30 if len(sizes) > 6 else 0)
        ax.set_xlabel("Input dimensions (N × K)")
        ax.grid(axis="y", alpha=0.25)
    runtime.set(ylabel="Mean time (ms)", yscale="log", title="Runtime · includes C reset")
    throughput.set(ylabel="Effective GFLOP/s", title="Throughput")
    handles, legend = runtime.get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"SYRK across input sizes · {threads}-thread budget for V16 and V17")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_sizes = " ".join(f"{n}x{k}" for n, k in DEFAULT_SIZES)
    parser.add_argument("sizes", metavar="NxK", nargs="*", type=parse_size,
                        help=f"defaults to {default_sizes}")
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--out", type=Path, default=Path("syrk_scaling.png"))
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    sizes = args.sizes or DEFAULT_SIZES
    threads = get_num_threads()
    print(f"V16: {threads} Numba threads, 1 BLAS thread per tile")
    print(f"V17: {threads} OpenBLAS threads requested")
    print(f"Measuring {args.reps} calls per point", flush=True)
    blas_results = measure_openblas(sizes, args.reps, threads)
    results = []
    for (n, k), blas_result in zip(sizes, blas_results):
        rows = measure_size(n, k, args.reps, METHODS[:-1]) + [blas_result]
        results.append(rows)
        for (label, _), (milliseconds, gflops) in zip(METHODS, rows):
            print(f"{n}x{k}  {label:<34} {milliseconds:9.3f} ms  {gflops:8.2f} GFLOP/s  PASS",
                  flush=True)
    plot_scaling(sizes, results, threads, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
