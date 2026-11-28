"""
compare_states.py - compara o estado final do cluster com a referencia local.

Uso:
  python cluster/compare_states.py cluster/estado_local.txt cluster/estado_final_p8.txt
  python cluster/compare_states.py cluster/estado_final_p1.txt cluster/estado_final_p8.txt

Le os dois arquivos no formato do nbody_mpi (cabecalho N + bloco DATA) e
mostra a diferenca maxima de posicao/velocidade/massa e a diferenca de
energia/drift. O veredito usa tolerancia relativa (padrao 1e-8).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np


def read_state(path: Path) -> tuple[int, np.ndarray]:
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
        parts = s.split()
        if len(parts) != 7:
            raise ValueError(f"{path}: linha com {len(parts)} colunas (esperado 7): {raw!r}")
        rows.append([float(x) for x in parts])
    if n is None:
        n = len(rows)
    if len(rows) != n:
        raise ValueError(f"{path}: N={n} mas {len(rows)} linhas de dados")
    return n, np.asarray(rows, dtype=np.float64)


def read_energy(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def norm_stats(delta: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    """Retorna (max abs, max abs normalizado pela escala, RMS)."""
    max_abs = float(np.max(np.abs(delta))) if delta.size else 0.0
    scale = float(np.max(np.linalg.norm(ref, axis=1))) if ref.size else 1.0
    scale = max(scale, 1e-300)
    rms = float(np.sqrt(np.mean(delta * delta))) if delta.size else 0.0
    return max_abs, max_abs / scale, rms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("state_a", type=Path, help="referencia (ex.: estado_local.txt)")
    ap.add_argument("state_b", type=Path, help="resultado (ex.: estado_final_p8.txt)")
    ap.add_argument("--energy-a", type=Path, default=None)
    ap.add_argument("--energy-b", type=Path, default=None)
    ap.add_argument("--tol", type=float, default=1e-8, help="tolerancia relativa (padrao 1e-8)")
    args = ap.parse_args()

    na, a = read_state(args.state_a)
    nb, b = read_state(args.state_b)
    if na != nb:
        raise SystemExit(f"ERRO: N diferente: {args.state_a}={na}, {args.state_b}={nb}")

    pa, va, ma = a[:, 0:3], a[:, 3:6], a[:, 6]
    pb, vb, mb = b[:, 0:3], b[:, 3:6], b[:, 6]

    dpos, dpos_rel, dpos_rms = norm_stats(pb - pa, pa)
    dvel, dvel_rel, dvel_rms = norm_stats(vb - va, va)
    dmass = float(np.max(np.abs(mb - ma)))

    print(f"A = {args.state_a}   N={na}")
    print(f"B = {args.state_b}   N={nb}")
    print()
    print(f"massa      max|dm| = {dmass:.3e}")
    print(f"posicao    max|dr| = {dpos:.3e}   rel = {dpos_rel:.3e}   RMS = {dpos_rms:.3e}")
    print(f"velocidade max|dv| = {dvel:.3e}   rel = {dvel_rel:.3e}   RMS = {dvel_rms:.3e}")

    ea_path = args.energy_a or args.state_a.with_name(
        args.state_a.name.replace("estado_local", "energia_local").replace("estado_final", "energia")
    )
    eb_path = args.energy_b or args.state_b.with_name(
        args.state_b.name.replace("estado_local", "energia_local").replace("estado_final", "energia")
    )
    if ea_path.exists() and eb_path.exists():
        ea = read_energy(ea_path)
        eb = read_energy(eb_path)
        print()
        for key in ("E0_tot", "E1_tot", "drift", "ms_per_step", "elapsed_s", "procs"):
            if key in ea and key in eb:
                va_, vb_ = ea[key], eb[key]
                if key in ("E0_tot", "E1_tot"):
                    rel = abs(vb_ - va_) / max(1e-300, abs(va_))
                    print(f"{key:12s} A={va_:.12e}  B={vb_:.12e}  rel={rel:.3e}")
                elif key in ("drift",):
                    print(f"{key:12s} A={va_:.3e}  B={vb_:.3e}  |dB-dA|={abs(vb_ - va_):.3e}")
                else:
                    print(f"{key:12s} A={va_:.6g}  B={vb_:.6g}")

    ok = (dmass == 0.0) and (dpos_rel <= args.tol) and (dvel_rel <= args.tol)
    print()
    if ok:
        print(f"VEREDITO: compativel (max rel <= {args.tol:.1e})")
    else:
        print(f"VEREDITO: divergencia acima da tolerancia {args.tol:.1e}")
        print("  (se a fisica e a IC sao as mesmas, veja a diferenca de drift e o max|dr|)")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
