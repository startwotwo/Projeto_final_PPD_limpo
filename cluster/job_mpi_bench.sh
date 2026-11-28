#!/bin/bash
# job_mpi_bench.sh - benchmark do backend MPI (C/MPI) no cluster.
#
# Roda os casos gerados por export_bench_inputs.py:
#   micro: N=500,1000,2000,5000,10000,20000,50000 (20 steps, eps=0.05)
#   longo: colisao N=1100 (300 steps, eps=0.01)
#
# Para cada caso roda P=1, 8, 20 e 40 processos e imprime uma linha CSV:
#   case,N,steps,procs,elapsed_s,ms_per_step,status
#
# Uso:
#   bash job_mpi_bench.sh
#   PROCS_LIST="8 40" bash job_mpi_bench.sh
#   CASES="bench_N5000.in" PROCS_LIST="40" bash job_mpi_bench.sh
#
# Saida: saida-bench-fast-<job>.out (stdout) e bench_<caso>_p<P>.out (log de cada run)
#
# Cada rank MPI e single-thread. Particao fast, 2 nos, 20 ranks/no e
# --cpus-per-task=2: reserva as 40 CPUs logicas de cada no (um rank por nucleo
# fisico), entao o job so comeca quando houver 2 nos inteiros livres e nao
# divide maquina com outros jobs. Todos os P rodam no mesmo job, nos mesmos nos.
#
# Tempo estimado nos c15/c18: ~10 min (quase todo no caso N=50000 com 1 rank,
# ~15 s por step). O limite de 30 min deixa folga.

#SBATCH -J nbody-bench
#SBATCH -o saida-bench-fast-%j.out
#SBATCH -p fast
#SBATCH -N 2
#SBATCH --ntasks-per-node=20
#SBATCH --cpus-per-task=2
#SBATCH -t 00:30:00

# ============================ CONFIGURE AQUI ============================
FONTE=nbody_mpi.c
PROCS_LIST="${PROCS_LIST:-1 8 20 40}"
CASES="${CASES:-bench_N500.in bench_N1000.in bench_N2000.in bench_N5000.in bench_long.in bench_N10000.in bench_N20000.in bench_N50000.in}"
# =======================================================================

BIN="${FONTE%.c}"

if [ -z "$SLURM_JOB_ID" ]; then
  cd "$(dirname "$0")" || exit 1
  SCRIPT=$(basename "$0")
  if [ ! -f "$FONTE" ]; then echo "ERRO: '$FONTE' nao esta em $PWD"; exit 1; fi
  if [ ! -f "bench_N500.in" ]; then
    echo "ERRO: entradas do benchmark nao encontradas."
    echo "Gere com: python cluster/export_bench_inputs.py"
    exit 1
  fi
  echo "compilando $FONTE ..."
  mpicc -O2 -o "$BIN" "$FONTE" -lm || { echo "ERRO: compilacao falhou."; exit 1; }
  sbatch "$SCRIPT"
  exit $?
fi

cd "$SLURM_SUBMIT_DIR" || exit 1

export OMPI_MCA_btl_tcp_if_include=200.18.104.0/24
export OMPI_MCA_oob_tcp_if_include=200.18.104.0/24

echo "job=$SLURM_JOB_ID  maquinas=$SLURM_JOB_NODELIST  slots=$SLURM_NTASKS"
date
echo
echo "=== processos por maquina (mpirun -n $SLURM_NTASKS) ==="
mpirun -n "$SLURM_NTASKS" --map-by ppr:20:node hostname | sort | uniq -c
echo

echo "case,N,steps,procs,elapsed_s,ms_per_step,status"

for case in $CASES; do
  if [ ! -f "$case" ]; then
    echo "AVISO: caso '$case' nao encontrado; pulando" >&2
    continue
  fi
  N=$(awk '/^N /{print $2; exit}' "$case" | tr -d '\r')
  STEPS=$(awk '/^steps /{print $2; exit}' "$case" | tr -d '\r')

  # normaliza CRLF (entradas geradas no Windows) para o C e o CSV
  tr -d '\r' < "$case" > entrada.in

  for P in $PROCS_LIST; do
    case "$P" in
      1)  MAP="--map-by ppr:1:node" ;;
      8)  MAP="--map-by ppr:4:node" ;;
      20) MAP="--map-by ppr:10:node" ;;
      40) MAP="--map-by ppr:20:node" ;;
      *)  MAP="" ;;
    esac

    out="bench_${case%.in}_p${P}.out"
    echo "--- $case  P=$P ---" >&2
    mpirun -n "$P" $MAP ./"$BIN" > "$out" 2>&1
    status=$?

    elapsed=$(awk '/^\[nbody_mpi\] tempo=/{for(i=1;i<=NF;i++) if($i ~ /^tempo=/){sub("tempo=","",$i); print $i; exit}}' "$out")
    ms=$(awk '/^\[nbody_mpi\] tempo=/{print $(NF-1); exit}' "$out")
    [ -n "$elapsed" ] || elapsed="NA"
    [ -n "$ms" ] || ms="NA"

    echo "$case,$N,$STEPS,$P,$elapsed,$ms,$status"

    if [ "$status" -ne 0 ]; then
      echo "ERRO no caso $case P=$P (status $status); ultimas linhas:" >&2
      tail -n 20 "$out" >&2
    fi
  done
done

echo
echo "=== FIM ==="
date
