#!/bin/bash
# Teste controlado: mesmo binario e mesmas entradas em 1 no inteiro (1/8/20 ranks).
# Usa o binario e as entradas da pasta ../grupo1_bench_fast no cluster.
#SBATCH -J nbody-1node
#SBATCH -o saida-1node-%x-%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=20
#SBATCH --cpus-per-task=2
#SBATCH -t 00:15:00
cd "$SLURM_SUBMIT_DIR" || exit 1
SRC="$SLURM_SUBMIT_DIR/../grupo1_bench_fast"
WD="run_$SLURM_JOB_NODELIST"
mkdir -p "$WD" && cd "$WD" || exit 1
echo "no=$SLURM_JOB_NODELIST particao=$SLURM_JOB_PARTITION job=$SLURM_JOB_ID"
lscpu | grep 'Model name'
echo "case,N,steps,procs,elapsed_s,ms_per_step,node"
for case in bench_N5000.in bench_N20000.in; do
  tr -d '\r' < "$SRC/$case" > entrada.in
  N=$(awk '/^N /{print $2; exit}' entrada.in)
  STEPS=$(awk '/^steps /{print $2; exit}' entrada.in)
  for P in 1 8 20; do
    for REP in 1 2 3; do
      out="${case%.in}_p${P}_r${REP}.out"
      mpirun -n "$P" "$SRC/nbody_mpi" > "$out" 2>&1 || { echo "ERRO $case P=$P"; tail -n 5 "$out"; continue; }
      elapsed=$(awk '/tempo=/{for(i=1;i<=NF;i++) if($i ~ /^tempo=/){sub("tempo=","",$i); print $i; exit}}' "$out")
      ms=$(awk '/tempo=/{print $(NF-1); exit}' "$out")
      echo "$case,$N,$STEPS,$P,$elapsed,$ms,$SLURM_JOB_NODELIST"
    done
  done
done
echo "=== FIM ==="
