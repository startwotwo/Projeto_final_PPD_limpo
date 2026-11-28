#!/bin/bash
# job_mpi_fast.sh - variante do job_mpi.sh para a particao fast.
#
# O script oficial da disciplina e o job_mpi.sh (normal,slow). Este aqui foi
# usado em 09/11/2026 porque a normal,slow estava 100% alocada e a fast tinha
# os nos c15 e c18 livres. Funcionou: 8 processos em 2 maquinas, MPI pela
# rede 200.18.104.x.
#
# Use somente se a fast estiver com dois nos livres; se estiver instavel,
# volte para o job_mpi.sh.
#
#   bash job_mpi_fast.sh

#SBATCH -J nbody-fast
#SBATCH -o saida-fast-%j.out
#SBATCH -p fast
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=2
#SBATCH -t 00:05:00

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
