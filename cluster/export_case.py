"""
export_case.py - gera o caso de teste do cluster e a referencia local.

O que faz:
  1. gera a condicao inicial de um preset (mesmo codigo de src/presets.py);
  2. grava cluster/entrada.in no formato que o nbody_mpi.c le;
  3. roda a MESMA fisica (leapfrog + forcas com softening) em Python/numba,
     com 1 processo, e grava cluster/estado_local.txt e cluster/energia_local.txt.

Assim o resultado do cluster pode ser comparado com o estado local corpo a corpo.

Uso (da raiz do repositorio):
  .venv312\\Scripts\\python cluster/export_case.py
  .venv312\\Scripts\\python cluster/export_case.py --preset plummer --N 3000 --steps 200
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.presets import (  # noqa: E402
    generate_galaxy_collision,
    generate_plummer_sphere,
    generate_spiral_galaxy,
)

try:
    from numba import njit
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"numba e necessario para a referencia local: {exc}")


@njit(cache=True)
def _forces(pos, mass, i0, i1, G, eps2, out):
    """Mesma ordem de soma do nbody_mpi.c: j crescente, j != i."""
    n = pos.shape[0]
    for i in range(i0, i1):
        xi = pos[i, 0]
        yi = pos[i, 1]
        zi = pos[i, 2]
        ax = 0.0
        ay = 0.0
        az = 0.0
        for j in range(n):
            if j == i:
                continue
            dx = pos[j, 0] - xi
            dy = pos[j, 1] - yi
            dz = pos[j, 2] - zi
            r2 = dx * dx + dy * dy + dz * dz + eps2
            inv_r = 1.0 / np.sqrt(r2)
            inv_r3 = inv_r * inv_r * inv_r
            s = G * mass[j] * inv_r3
            ax += s * dx
            ay += s * dy
            az += s * dz
        out[i - i0, 0] = ax
        out[i - i0, 1] = ay
        out[i - i0, 2] = az


@njit(cache=True)
def _energy(pos, vel, mass, G, eps2):
    """Epot = -sum_{i<j} G mi mj / r, igual ao total_energy() do projeto."""
    n = pos.shape[0]
    ek = 0.0
    ep = 0.0
    for i in range(n):
        vx = vel[i, 0]
        vy = vel[i, 1]
        vz = vel[i, 2]
        ek += 0.5 * mass[i] * (vx * vx + vy * vy + vz * vz)

        xi = pos[i, 0]
        yi = pos[i, 1]
        zi = pos[i, 2]
        for j in range(i + 1, n):
            dx = pos[j, 0] - xi
            dy = pos[j, 1] - yi
            dz = pos[j, 2] - zi
            r2 = dx * dx + dy * dy + dz * dz + eps2
            ep -= G * mass[i] * mass[j] / np.sqrt(r2)
    return ek, ep


def fmt(x: float) -> str:
    return format(float(x), ".17g")


def write_input(path: Path, pos, vel, mass, *, preset: str, seed: int,
                steps: int, dt: float, eps: float, G: float) -> None:
    n = len(mass)
    lines = [
        "# nbody_mpi input v1",
        f"# preset {preset} seed {seed}",
        f"N {n}",
        f"steps {steps}",
        f"dt {fmt(dt)}",
        f"eps {fmt(eps)}",
        f"G {fmt(G)}",
        "DATA",
        "# x y z vx vy vz mass",
    ]
    for i in range(n):
        lines.append(" ".join((
            fmt(pos[i, 0]), fmt(pos[i, 1]), fmt(pos[i, 2]),
            fmt(vel[i, 0]), fmt(vel[i, 1]), fmt(vel[i, 2]),
            fmt(mass[i]),
        )))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_state(path: Path, pos, vel, mass) -> None:
    n = len(mass)
    lines = [
        "# nbody_mpi final state (Python reference)",
        f"N {n}",
        "DATA",
        "# x y z vx vy vz mass",
    ]
    for i in range(n):
        lines.append(" ".join((
            fmt(pos[i, 0]), fmt(pos[i, 1]), fmt(pos[i, 2]),
            fmt(vel[i, 0]), fmt(vel[i, 1]), fmt(vel[i, 2]),
            fmt(mass[i]),
        )))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="galaxy", choices=["galaxy", "plummer", "collision"])
    ap.add_argument("--N", type=int, default=5000, help="numero de corpos (exceto collision)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--G", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) Condicao inicial (identica a usada no Python)
    if args.preset == "galaxy":
        n_disk = int(args.N * 0.7)
        pos, vel, mass, _ = generate_spiral_galaxy(
            N_disk=n_disk, N_bulge=args.N - n_disk, seed=args.seed
        )
    elif args.preset == "plummer":
        pos, vel, mass = generate_plummer_sphere(args.N, seed=args.seed)
    elif args.preset == "collision":
        pos, vel, mass, _ = generate_galaxy_collision(seed=args.seed)
    else:  # pragma: no cover
        raise SystemExit(args.preset)

    pos = np.ascontiguousarray(pos, dtype=np.float64)
    vel = np.ascontiguousarray(vel, dtype=np.float64)
    mass = np.ascontiguousarray(mass, dtype=np.float64)
    n = len(mass)
    eps2 = args.eps * args.eps

    entrada = outdir / "entrada.in"
    write_input(entrada, pos, vel, mass, preset=args.preset, seed=args.seed,
                steps=args.steps, dt=args.dt, eps=args.eps, G=args.G)
    print(f"[export] {entrada}  N={n}  steps={args.steps}  dt={args.dt}  eps={args.eps}")

    # 2) Referencia local: mesmo leapfrog, 1 processo, numba
    pos0 = pos.copy()
    vel0 = vel.copy()
    accel = np.empty_like(pos)

    _forces(pos, mass, 0, n, args.G, eps2, accel)  # compila o kernel (fora do tempo)
    ek0, ep0 = _energy(pos0, vel0, mass, args.G, eps2)
    e0 = ek0 + ep0

    half_dt = 0.5 * args.dt
    t0 = time.perf_counter()
    for _ in range(args.steps):
        vel += accel * half_dt
        pos += vel * args.dt
        _forces(pos, mass, 0, n, args.G, eps2, accel)
        vel += accel * half_dt
    elapsed = time.perf_counter() - t0

    ek1, ep1 = _energy(pos, vel, mass, args.G, eps2)
    e1 = ek1 + ep1
    drift = abs(e1 - e0) / max(1e-300, abs(e0))
    ms_step = 1000.0 * elapsed / args.steps

    estado = outdir / "estado_local.txt"
    energia = outdir / "energia_local.txt"
    write_state(estado, pos, vel, mass)
    energia.write_text("\n".join([
        f"N {n}",
        f"steps {args.steps}",
        f"dt {fmt(args.dt)}",
        f"eps {fmt(args.eps)}",
        f"G {fmt(args.G)}",
        "procs 1",
        f"E0_kin {fmt(ek0)}",
        f"E0_pot {fmt(ep0)}",
        f"E0_tot {fmt(e0)}",
        f"E1_kin {fmt(ek1)}",
        f"E1_pot {fmt(ep1)}",
        f"E1_tot {fmt(e1)}",
        f"drift {fmt(drift)}",
        f"elapsed_s {fmt(elapsed)}",
        f"ms_per_step {fmt(ms_step)}",
    ]) + "\n", encoding="utf-8")

    meta = {
        "preset": args.preset,
        "seed": args.seed,
        "N": n,
        "steps": args.steps,
        "dt": args.dt,
        "eps": args.eps,
        "G": args.G,
        "E0_tot": e0,
        "E1_tot": e1,
        "drift": drift,
        "elapsed_s": elapsed,
        "ms_per_step": ms_step,
    }
    (outdir / "caso.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"[local] E0={e0:.12e}  E1={e1:.12e}  drift={drift:.3e}")
    print(f"[local] {elapsed:.3f} s  {ms_step:.2f} ms/step  (1 processo, numba)")
    print(f"[local] {estado}  {energia}")


if __name__ == "__main__":
    main()
