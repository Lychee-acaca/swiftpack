"""Run the presentation's V16 input grid through Bart's SYRK roofline model."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", "16")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demos"))
import run_roofline as bart
import syrk_numba_bench as bench
from numba import threading_layer

SIZES = (250, 500, 1000, 2000)


def main():
    out = ROOT / "presentation/syrk/v16_roofline"
    out.mkdir(parents=True, exist_ok=True)
    machine = bart.rl.load_machine(out)
    roofs = bart.rl.build_roofs(machine)
    bart.rl.print_roofs(roofs, machine)
    name = bench.v16_diagonal_multioutput.__name__
    results = []
    with patch.object(bench, "FUNCTIONS", [(bench.v00_python.__name__, bench.v00_python), (name, bench.v16_diagonal_multioutput)]):
        for n in SIZES:
            for k in SIZES:
                rows = bench.run_benchmark((n, k), 1.25, -0.4, "N", "U")
                (row,) = [r for r in bart._coerce_rows(rows, []) if r["name"] == name]
                if not row["correct"]:
                    raise ValueError(f"V16 failed the reference check at {n} × {k}")
                row.update(numba=True, parallel=True, python=False)
                run = dict(kernel="syrk", n=n, globals={"K": k}, rows=[row],
                           threading_layer=threading_layer())
                result = bart.analyze(run, roofs)
                (point,) = result["points"]
                assert not result["warnings"] and math.isclose(point["F"], n*(n+1)*k)
                assert point["B"] == 8*n*(n+k)
                point.update(name=f"{n} × {k}", N=n, K=k)
                results.append(result)
                print(f"{n} × {k}: {point['P']:.2f} GFLOP/s  PASS", flush=True)

    points = [result["points"][0] for result in results]
    report = dict(results=results, roofs=roofs, machine=machine)
    args = bart.parse_args([])
    fig = bart.rl.roofline_figure(
        points, roofs, "SYRK V16 · Roofline by input size (N × K)",
        bart._subtitle(report, []), bart.footnotes(report, args), theme=bart.THEME)
    bart.rl.save_figure(fig, out, "v16_roofline")
    bart.rl.write_csv(points, out / "v16_roofline.csv", cpu=machine["cpu"],
                      extra=[("N", "N"), ("K", "K")])


if __name__ == "__main__":
    main()
