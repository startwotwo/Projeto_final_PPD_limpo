"""
export_bench_inputs.py - gera as entradas do benchmark do cluster.

Casos do microbenchmark de forca (mesmos N do benchmark local antigo):

  microbenchmark: N = 500, 1000, 2000, 5000, 10000, 20000, 50000
    - generate_spiral_galaxy(N_disk=0.7N, N_bulge=0.3N, seed=42)
    - eps=0.05, dt=0.005, 20 steps (media estavel de forca + Allgather)

  simulacao longa: colisao N=1100
    - generate_galaxy_collision(... seed=42), igual ao benchmark
    - eps=0.01, dt=0.005, 300 steps

Uso (da raiz do repositorio):
  .venv312\\Scripts\\python cluster/export_bench_inputs.py
  .venv312\\Scripts\\python cluster/export_bench_inputs.py --outdir C:\\temp\\bench
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_case import write_input  # noqa: E402
from src.presets import generate_galaxy_collision, generate_spiral_galaxy  # noqa: E402

MICRO_NS = (500, 1000, 2000, 5000, 10000, 20000, 50000)
MICRO_STEPS = 20
MICRO_EPS = 0.05
LONG_STEPS = 300
LONG_EPS = 0.01


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent / "bench_inputs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for n in MICRO_NS:
        n_disk = int(n * 0.7)
        pos, vel, mass, _ = generate_spiral_galaxy(
            N_disk=n_disk, N_bulge=n - n_disk, seed=args.seed
        )
        path = outdir / f"bench_N{n}.in"
        write_input(
            path,
            np.ascontiguousarray(pos, dtype=np.float64),
            np.ascontiguousarray(vel, dtype=np.float64),
            np.ascontiguousarray(mass, dtype=np.float64),
            preset="galaxy",
            seed=args.seed,
            steps=MICRO_STEPS,
            dt=0.005,
            eps=MICRO_EPS,
            G=1.0,
        )
        manifest.append({"case": path.name, "N": n, "steps": MICRO_STEPS,
                         "dt": 0.005, "eps": MICRO_EPS, "kind": "micro"})
        print(f"[bench] {path}  N={n} steps={MICRO_STEPS} eps={MICRO_EPS}")

    pos, vel, mass, _ = generate_galaxy_collision(
        N_disk1=400, N_bulge1=150, N_disk2=400, N_bulge2=150,
        separation=6, impact_param=1.0, rel_vel_factor=0.45, seed=args.seed,
    )
    path = outdir / "bench_long.in"
    write_input(
        path,
        np.ascontiguousarray(pos, dtype=np.float64),
        np.ascontiguousarray(vel, dtype=np.float64),
        np.ascontiguousarray(mass, dtype=np.float64),
        preset="collision",
        seed=args.seed,
        steps=LONG_STEPS,
        dt=0.005,
        eps=LONG_EPS,
        G=1.0,
    )
    manifest.append({"case": path.name, "N": len(mass), "steps": LONG_STEPS,
                     "dt": 0.005, "eps": LONG_EPS, "kind": "long"})
    print(f"[bench] {path}  N={len(mass)} steps={LONG_STEPS} eps={LONG_EPS}")

    (outdir / "bench_cases.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
