#!/bin/bash
# job_mpi_full.sh - teste usando as 40 CPUs logicas de cada no (20 ranks/no).
# Mantem --cpus-per-task=2 (um rank por nucleo fisico, com HT).
# Total: 2 nos x 20 ranks = 40 processos MPI; 80 CPUs logicas reservadas.
#
# Variante da job_mpi_fast.sh. A job_mpi.sh oficial continua com 4 ranks/no
# na normal,slow. Use esta so para medir o limite de escalabilidade.
#
#   bash job_mpi_full.sh

#SBATCH -J nbody-full
#SBATCH -o saida-full-%j.out
#SBATCH -p fast
#SBATCH -N 2
#SBATCH --ntasks-per-node=20
#SBATCH --cpus-per-task=2
#SBATCH -t 00:10:00

# ============================ CONFIGURE AQUI ============================
FONTE=nbody_mpi.c
ARGUMENTOS=""
ENTRADA_STDIN=""
# =======================================================================

BIN="${FONTE%.c}"

if [ -z "$SLURM_JOB_ID" ]; then
  cd "$(dirname "$0")" || exit 1
  SCRIPT=$(basename "$0")
  if [ ! -f "$FONTE" ]; then echo "ERRO: '$FONTE' nao esta em $PWD"; exit 1; fi
  if [ ! -f "entrada.in" ]; then echo "ERRO: 'entrada.in' nao esta em $PWD"; exit 1; fi
  echo "compilando $FONTE ..."
  mpicc -O2 -o "$BIN" "$FONTE" -lm || { echo "ERRO: compilacao falhou. Nada foi para a fila."; exit 1; }
  sbatch "$SCRIPT"
  exit $?
fi

cd "$SLURM_SUBMIT_DIR" || exit 1

export OMPI_MCA_btl_tcp_if_include=200.18.104.0/24
export OMPI_MCA_oob_tcp_if_include=200.18.104.0/24

echo "job=$SLURM_JOB_ID  maquinas=$SLURM_JOB_NODELIST  processos=$SLURM_NTASKS"
date
echo

echo "=== processos por maquina ==="
mpirun -n "$SLURM_NTASKS" hostname | sort | uniq -c
echo

echo "=== execucao: ./$BIN $ARGUMENTOS ==="
INICIO=$(date +%s.%N)
mpirun -n "$SLURM_NTASKS" ./"$BIN" $ARGUMENTOS
STATUS=$?
FIM=$(date +%s.%N)
echo
echo "=== fim: codigo de saida $STATUS, $(awk -v a="$INICIO" -v b="$FIM" 'BEGIN{printf "%.2f", b-a}') s no total ==="
date
exit $STATUS
