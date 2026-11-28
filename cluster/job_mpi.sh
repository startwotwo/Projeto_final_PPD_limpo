#!/bin/bash
# job_mpi.sh - modelo da disciplina para rodar UM programa MPI em C no cluster openhpc (UFSCar).
#
# Este arquivo e o modelo da professora. A UNICA coisa alterada foi o bloco
# "CONFIGURE AQUI" (FONTE/ARGUMENTOS/ENTRADA_STDIN) para o nbody_mpi.c.
#
# Coloque na MESMA pasta: este script, nbody_mpi.c e entrada.in.
#
#   bash job_mpi.sh          # compila AQUI e poe na fila (NAO use 'sbatch job_mpi.sh')
#   squeue -u $USER          # PD = na fila, R = rodando, sumiu da lista = terminou
#   cat saida-<numero>.out
#
# Por que 'bash' e nao 'sbatch': os nos de computacao nao tem os cabecalhos do C
# (stdio.h etc.), entao compilar dentro do job falha. O script compila no no de
# login e so depois chama o sbatch sozinho.
#
# Nao precisa de container (Singularity): gcc 9.4 + OpenMPI 4.1.1 ja vem
# carregados no cluster.

#SBATCH -J nbody-grupo             # nome que aparece no squeue
#SBATCH -o saida-%j.out            # %j vira o numero do job
#SBATCH -p normal,slow             # roda na que liberar primeiro (as duas tem nos de 40 CPUs)
#SBATCH --exclude=c23              # c23 tem 96 CPUs e os outros 40: misturar desbalanceia
#SBATCH -N 2                       # numero de MAQUINAS (2 = memoria distribuida de verdade)
#SBATCH --ntasks-per-node=4        # processos por maquina. Total = N x este valor (max 20)
#SBATCH --cpus-per-task=2          # NAO MUDE: cada nucleo fisico tem 2 "CPUs" (hyperthreading).
#                                    Sem isto, 2 processos dividem o mesmo nucleo.
#SBATCH -t 00:15:00                # tempo maximo. Quanto menor, mais cedo sai da fila
##SBATCH --mem-per-cpu=1G          # padrao e 500 MB por processo. Tire um '#' se der oom-kill
#
# Aviso por e-mail: tire um '#' das duas linhas abaixo. ATENCAO: em 13/10/2026 o
# servidor de e-mail do cluster (postfix) estava desligado - teste antes de contar com isso.
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=SEU_EMAIL@estudante.ufscar.br

# ============================ CONFIGURE AQUI ============================
FONTE=nbody_mpi.c        # seu codigo-fonte
ARGUMENTOS=""            # argumentos de linha de comando (pode ficar "")
ENTRADA_STDIN=""         # so se o programa le com scanf/stdin (./prog < arquivo):
                         # coloque o nome do arquivo aqui. Se o programa abre o
                         # arquivo sozinho com fopen(), deixe "" - basta o
                         # arquivo estar nesta pasta.
# =======================================================================

BIN="${FONTE%.c}"

# ------------------------------------------------------------------------
# Fase 1 - no de login ('bash job_mpi.sh'): confere, compila, poe na fila.
# ------------------------------------------------------------------------
if [ -z "$SLURM_JOB_ID" ]; then
  cd "$(dirname "$0")" || exit 1
  SCRIPT=$(basename "$0")

  if [ ! -f "$FONTE" ]; then
    echo "ERRO: '$FONTE' nao esta em $PWD"; exit 1
  fi
  if [ -n "$ENTRADA_STDIN" ] && [ ! -f "$ENTRADA_STDIN" ]; then
    echo "ERRO: entrada '$ENTRADA_STDIN' nao esta em $PWD"; exit 1
  fi
  if [ ! -f "entrada.in" ]; then
    echo "ERRO: 'entrada.in' nao esta em $PWD"; exit 1
  fi

  echo "compilando $FONTE ..."
  mpicc -O2 -o "$BIN" "$FONTE" -lm || { echo "ERRO: compilacao falhou. Nada foi para a fila."; exit 1; }
  sbatch "$SCRIPT"
  exit $?
fi

# ------------------------------------------------------------------------
# Fase 2 - no de computacao (o Slurm executa esta parte).
# ------------------------------------------------------------------------
cd "$SLURM_SUBMIT_DIR" || exit 1

# OBRIGATORIO: na rede 192.168.22.x um no nao consegue abrir conexao TCP com
# outro, e e essa que o MPI escolhe sozinho - ele trava na primeira mensagem
# entre maquinas. A rede 200.18.104.x funciona (testado em 15/10/2026).
export OMPI_MCA_btl_tcp_if_include=200.18.104.0/24
export OMPI_MCA_oob_tcp_if_include=200.18.104.0/24

echo "job=$SLURM_JOB_ID  maquinas=$SLURM_JOB_NODELIST  processos=$SLURM_NTASKS"
date
echo

if [ ! -x "$BIN" ] || [ "$FONTE" -nt "$BIN" ]; then
  echo "ERRO: o executavel '$BIN' nao existe ou e mais antigo que '$FONTE'."
  echo "      Envie com 'bash job_mpi.sh', nao 'sbatch job_mpi.sh': o bash compila antes."
  exit 1
fi

# Se aparecer uma maquina so, o programa rodou em memoria compartilhada.
echo "=== processos por maquina ==="
mpirun -n "$SLURM_NTASKS" hostname | sort | uniq -c
echo

echo "=== execucao: ./$BIN $ARGUMENTOS ==="
INICIO=$(date +%s.%N)
if [ -n "$ENTRADA_STDIN" ]; then
  # o MPI entrega o stdin so para o rank 0; ele que distribui para os outros
  mpirun -n "$SLURM_NTASKS" ./"$BIN" $ARGUMENTOS < "$ENTRADA_STDIN"
else
  mpirun -n "$SLURM_NTASKS" ./"$BIN" $ARGUMENTOS
fi
STATUS=$?
FIM=$(date +%s.%N)
echo

echo "=== fim: codigo de saida $STATUS, $(awk -v a="$INICIO" -v b="$FIM" 'BEGIN{printf "%.2f", b-a}') s no total ==="
date
exit $STATUS
