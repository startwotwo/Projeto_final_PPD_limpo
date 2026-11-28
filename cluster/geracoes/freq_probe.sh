#!/bin/bash
# Sonda de frequencia/energia do no: amostra o clock durante 1 e 20 ranks.
#SBATCH -J nbody-freq
#SBATCH -o freq-%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=20
#SBATCH --cpus-per-task=2
#SBATCH -t 00:05:00
cd "$SLURM_SUBMIT_DIR" || exit 1
SRC="$SLURM_SUBMIT_DIR/../grupo1_bench_fast"
WD="freq_$SLURM_JOB_NODELIST"; mkdir -p "$WD" && cd "$WD" || exit 1
echo "no=$SLURM_JOB_NODELIST"
lscpu | grep 'Model name'
c=/sys/devices/system/cpu/cpu0/cpufreq
echo "governor=$(cat $c/scaling_governor 2>/dev/null || echo n/d) driver=$(cat $c/scaling_driver 2>/dev/null || echo n/d)"
echo "max_khz=$(cat $c/cpuinfo_max_freq 2>/dev/null || echo n/d) scaling_max=$(cat $c/scaling_max_freq 2>/dev/null || echo n/d)"
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo n/d) boost=$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo n/d)"
echo "load_antes=$(cut -d' ' -f1-3 /proc/loadavg)"
echo "processos de outros usuarios com CPU > 20%:"; ps -eo user,pcpu,comm --sort=-pcpu | awk -v me="$USER" 'NR>1 && $1!=me && $2>20' | head -5
tr -d '\r' < "$SRC/bench_N20000.in" > entrada.in
for P in 1 20; do
  mpirun -n $P "$SRC/nbody_mpi" > p$P.out 2>&1 &
  PID=$!
  sleep 2
  for k in 1 2; do
    # P maiores clocks (os ocupados) entre as CPUs logicas
    grep 'cpu MHz' /proc/cpuinfo | awk '{print $4}' | sort -rn | head -n $P | awk -v p=$P '{s+=$1; n++; if(n==1)mx=$1; mn=$1} END {printf "P=%d clock das %d CPUs mais rapidas: media %.0f min %.0f max %.0f MHz\n", p, n, s/n, mn, mx}'
    sleep 0.7
  done
  wait $PID
  grep 'tempo=' p$P.out
done
