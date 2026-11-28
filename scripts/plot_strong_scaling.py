"""
plot_strong_scaling.py - grafico de strong scaling (speedup e eficiencia x P)
usando SO dados ja medidos (nao roda benchmark).

Fontes:
  - Numba local (i7-14700K), N=5000, 200 passos: cluster/bench_local_numba.py
    (valores registrados em cluster/README.md; o script nao grava arquivo).
  - C/MPI cluster OpenHPC, nos fast c15+c18, N=5000, 200 passos:
    cluster/saida-1p-1151977.out, saida-fast-1151975.out, saida-full-1151993.out
  - Varredura C/MPI, nos slow c3+c4 (inteiros), 20 passos, job 1155939:
    cluster/bench_results_slow_1155939.csv (1/8/20/40 ranks; o grafico mostra um subconjunto de N)

Speedup S(P) = t(1)/t(P) com o MESMO codigo no MESMO tipo de maquina.
Eficiencia E(P) = S(P)/P.

Uso:
  python scripts/plot_strong_scaling.py
Saida:
  benchmark_results/plots/strong_scaling.png
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CL = ROOT / "cluster"
OUT = ROOT / "benchmark_results" / "plots" / "strong_scaling.png"

# paleta categórica validada (slots 1 e 2) + tinta/grade neutras
C_NUMBA = "#2a78d6"
C_MPI = "#eb6834"
INK = "#2b2b29"
INK_2 = "#6b6a63"
GRID = "#e6e5e0"
# varredura: rampa neutra clara->escura por N (magnitude, contexto)
# N<5000 fica so na tabela: com 20 passos os pontos de 8/20 ranks subestimam a eficiencia
SWEEP_GRAYS = {5000: "#b4b3aa", 10000: "#807f77", 50000: "#45443f"}

# Numba local, N=5000 (cluster/README.md, bench_local_numba.py)
NUMBA = {1: 57.89, 8: 16.51, 28: 6.07}


def ms_from_out(path: Path) -> tuple[int, float]:
    txt = path.read_text(encoding="utf-8", errors="replace")
    procs = int(re.search(r"procs=(\d+)", txt).group(1))
    ms = float(re.search(r"([\d.]+) ms/step", txt).group(1))
    return procs, ms


def mpi_fast() -> dict[int, float]:
    out = {}
    for f in ("saida-1p-1151977.out", "saida-fast-1151975.out", "saida-full-1151993.out"):
        p, ms = ms_from_out(CL / f)
        out[p] = ms
    return out


def sweep() -> dict[int, dict[int, float]]:
    """{N: {P: ms}} da varredura nos nos slow c3+c4. 1/8/20 ranks: 20 passos;
    40 ranks: execucao longa (cluster/geracoes/saida-long40-v3-*.out)."""
    data: dict[int, dict[int, float]] = {}
    f = "bench_results_slow_1155939.csv"
    for r in csv.DictReader((CL / f).open(encoding="utf-8")):
        if not r["case"].startswith("bench_N") or r["status"].strip() != "0":
            continue
        n, p, ms = int(r["N"]), int(r["procs"]), float(r["ms_per_step"])
        if n in SWEEP_GRAYS:
            data.setdefault(n, {})[p] = ms
    for out in (CL / "geracoes").glob("saida-long40-v3-*.out"):
        for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
            c = line.strip().split(",")
            if len(c) == 7 and c[0].startswith("bench_N") and c[3] == "40" and int(c[1]) in SWEEP_GRAYS:
                data[int(c[1])][40] = float(c[5])
    return data


def speedup(t: dict[int, float]) -> tuple[list[int], list[float], list[float]]:
    ps = sorted(t)
    s = [t[1] / t[p] for p in ps]
    e = [si / p * 100 for si, p in zip(s, ps)]
    return ps, s, e


def style(ax, ylabel):
    ax.set_xlabel("Nº de threads (Numba) / ranks (MPI)", color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK_2)
    ax.set_xticks([1, 8, 20, 28, 40])
    ax.set_xlim(0, 43)


def main() -> None:
    fast = mpi_fast()
    sw = sweep()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.patch.set_facecolor("white")

    # ideal
    a1.plot([1, 40], [1, 40], "--", color=INK_2, linewidth=1.2, label="ideal (S = P)")
    a2.axhline(100, linestyle="--", color=INK_2, linewidth=1.2)

    # contexto: varredura N (slow, nos compartilhados)
    for n in sorted(sw):
        ps, s, e = speedup(sw[n])
        kw = dict(color=SWEEP_GRAYS.get(n, INK_2), linewidth=1.5, marker="o", markersize=5)
        a1.plot(ps, s, label=f"C/MPI c3+c4 (Xeon v3), N={n}", **kw)
        a2.plot(ps, e, **kw)
        a2.annotate(f"N={n}", (ps[-1], e[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK_2)

    # destaque: N=5000, 200 passos
    for t, c, lab, mk in ((NUMBA, C_NUMBA, "Numba local i7-14700K, N=5000", "s"),
                          (fast, C_MPI, "C/MPI c15+c18 (Xeon v4), N=5000", "D")):
        ps, s, e = speedup(t)
        kw = dict(color=c, linewidth=2.2, marker=mk, markersize=8,
                  markeredgecolor="white", markeredgewidth=1.5, zorder=5)
        a1.plot(ps, s, label=lab, **kw)
        a2.plot(ps, e, **kw)
        a1.annotate(f"{s[-1]:.1f}×", (ps[-1], s[-1]), xytext=(8, -2), textcoords="offset points",
                    fontsize=10, color=INK, fontweight="bold")
        a2.annotate(f"{e[-1]:.0f}%", (ps[-1], e[-1]), xytext=(8, -2), textcoords="offset points",
                    fontsize=10, color=INK, fontweight="bold")

    style(a1, "Speedup  S(P) = t(1) / t(P)")
    a1.set_ylim(0, 42)
    a1.set_title("Speedup", loc="left", color=INK, fontsize=12, fontweight="bold")
    style(a2, "Eficiência  E(P) = S(P) / P  (%)")
    a2.set_ylim(0, 110)
    a2.set_title("Eficiência paralela", loc="left", color=INK, fontsize=12, fontweight="bold")

    h, l = a1.get_legend_handles_labels()
    order = [l.index(x) for x in l if not x.startswith("C/MPI c3+c4")] + \
            [l.index(x) for x in l if x.startswith("C/MPI c3+c4")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=3,
               frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Strong scaling — mesmo código, 1 → P threads/ranks (gerado a partir dos arquivos de resultados)",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.text(0.01, 0.905, "c3+c4: 2 nós inteiros; 40 ranks de execuções longas, 8 e 20 ranks de 20 passos; "
             "1 execução por ponto. Ver cluster/README.md.", fontsize=8.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.13, 1, 0.9))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"salvo: {OUT}")
    for name, t in (("numba", NUMBA), ("mpi_fast", fast)):
        ps, s, e = speedup(t)
        print(name, [(p, round(si, 2), round(ei)) for p, si, ei in zip(ps, s, e)])


if __name__ == "__main__":
    main()
