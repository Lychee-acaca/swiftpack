"""Apply a SwiftPack row-tiling schedule to triangular SYRK."""
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swiftpack import LoopTiling, Scheduler, swiftpack


class SyrkRowTilingScheduler(Scheduler):
    def __init__(self, tile_size):
        self.tile_size = tile_size

    def schedule(self, tree):
        return [(LoopTiling, {"target_loop": "i", "tile_size": self.tile_size})]


def syrk_scalar(X, C, alpha, beta, upper):
    n, k = X.shape
    for i in range(n):
        start = i if upper else 0
        stop = n if upper else i + 1
        for j in range(start, stop):
            dot = 0.0
            for l in range(k):
                dot += X[i, l] * X[j, l]
            C[i, j] = alpha * dot + beta * C[i, j]


def main():
    tile_size = 16
    tiled_syrk = swiftpack(
        syrk_scalar, scheduler=SyrkRowTilingScheduler(tile_size), parallel=False
    )
    rng = np.random.default_rng(42)
    alpha, beta = 1.25, -0.4

    for n, k in [(32, 17), (37, 19)]:
        X = rng.standard_normal((n, k))
        initial = rng.standard_normal((n, n))
        update = alpha * (X @ X.T) + beta * initial

        for upper in (True, False):
            active = np.triu_indices(n) if upper else np.tril_indices(n)
            inactive = np.tril_indices(n, -1) if upper else np.triu_indices(n, 1)
            result = initial.copy()
            tiled_syrk(X, result, alpha, beta, upper)
            np.testing.assert_allclose(result[active], update[active], atol=1e-12)
            np.testing.assert_array_equal(result[inactive], initial[inactive])
        print(f"PASS: N={n}, K={k}, tile={tile_size}, both triangles")


if __name__ == "__main__":
    main()
