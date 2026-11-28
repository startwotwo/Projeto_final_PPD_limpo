"""
bench_local_numba.py - mede o numba PARALELO local no mesmo caso do cluster.

O `export_case.py` usa de proposito o kernel numba de 1 thread e sem fastmath:
e ele que da o estado bit a bit igual ao C/MPI. Este script mede o outro
backend do projeto, `src/nbody_numba.py` (`parallel=True, fastmath=True`,
`prange`), que usa todos os threads da maquina local.

Ele NAO substitui a referencia: fastmath/paralelismo mudam a ordem das somas,
entao o estado final difere nos ultimos bits (mas fica dentro de ~1e-15).
Serve para comparar desempenho local com o cluster.

Uso (da raiz do repositorio):
  .venv312\\Scripts\\python cluster/bench_local_numba.py
  .venv312\\Scripts\\python cluster/bench_local_numba.py --threads 1,4,8,14,28
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numba
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nbody_numba import compute_forces_numba  # noqa: E402


def read_input(path: Path):
    n = steps = None
    dt = eps = G = None
    in_data = False
    rows: list[list[float]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if not in_data:
            if s.upper().startswith("DATA"):
                in_data = True
                continue
            parts = s.split()
            key = parts[0]
            if key == "N":
                n = int(parts[1])
            elif key == "steps":
                steps = int(parts[1])
            elif key == "dt":
                dt = float(parts[1])
            elif key == "eps":
                eps = float(parts[1])
            elif key == "G":
                G = float(parts[1])
            continue
        rows.append([float(x) for x in s.split()])
    arr = np.asarray(rows, dtype=np.float64)
    return n, steps, dt, eps, G, arr[:, 0:3].copy(), arr[:, 3:6].copy(), arr[:, 6].copy()


def read_state(path: Path):
    n = None
    in_data = False
    rows: list[list[float]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if not in_data:
            if s.upper().startswith("DATA"):
                in_data = True
                continue
            parts = s.split()
            if parts[0] == "N":
                n = int(parts[1])
            continue
        rows.append([float(x) for x in s.split()])
    arr = np.asarray(rows, dtype=np.float64)
    return n, arr[:, 0:3].copy(), arr[:, 3:6].copy(), arr[:, 6].copy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entrada", type=Path, default=ROOT / "cluster" / "entrada.in")
    ap.add_argument("--referencia", type=Path, default=ROOT / "cluster" / "estado_local.txt")
    ap.add_argument("--threads", default="1,2,4,8,14,28")
    ap.add_argument("--steps", type=int, default=None, help="sobrescreve o steps do entrada.in")
    args = ap.parse_args()

    n, steps_in, dt, eps, G, pos0, vel0, mass = read_input(args.entrada)
    steps = args.steps or steps_in
    ref_n, ref_pos, ref_vel, _ = read_state(args.referencia)
    if ref_n != n:
        raise SystemExit(f"N diferente: entrada={n}, referencia={ref_n}")

    max_threads = numba.get_num_threads()
    requested = []
    for token in args.threads.split(","):
        t = int(token.strip())
        if t > 0 and t not in requested:
            requested.append(t)
    requested = [min(t, max_threads) for t in requested]
    requested = sorted(set(requested))

    print(f"caso N={n} steps={steps} dt={dt} eps={eps} G={G}")
    print(f"numba {numba.__version__}, camada {numba.threading_layer()}, max_threads={max_threads}")
    print(f"referencia: {args.referencia} (kernel de 1 thread, sem fastmath)")
    print()
    print(f"{'threads':>7} {'tempo(s)':>10} {'ms/step':>9} {'max|dr|':>10} {'rel':>10} {'max|dv|':>10}")

    scale = max(float(np.max(np.linalg.norm(ref_pos, axis=1))), 1e-300)
    for threads in requested:
        numba.set_num_threads(threads)
        pos = pos0.copy()
        vel = vel0.copy()
        accel = compute_forces_numba(pos, mass, G, eps)  # compila / warmup
        t0 = time.perf_counter()
        for _ in range(steps):
            vel += accel * (0.5 * dt)
            pos += vel * dt
            accel = compute_forces_numba(pos, mass, G, eps)
            vel += accel * (0.5 * dt)
        elapsed = time.perf_counter() - t0
        dpos = float(np.max(np.abs(pos - ref_pos)))
        dvel = float(np.max(np.abs(vel - ref_vel)))
        print(
            f"{threads:7d} {elapsed:10.3f} {1000.0 * elapsed / steps:9.2f} "
            f"{dpos:10.3e} {dpos / scale:10.3e} {dvel:10.3e}"
        )


if __name__ == "__main__":
    main()
