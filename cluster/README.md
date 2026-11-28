# Cluster UFSCar (OpenHPC) — N-body em C/MPI

Esta pasta é a implementação de **memória distribuída** do projeto executada no cluster OpenHPC da UFSCar (Slurm + OpenMPI 4.1.1, gcc 9.4). Ela contém os três arquivos pedidos pela disciplina — `job_mpi.sh`, `nbody_mpi.c` e `entrada.in` — mais os scripts de geração, comparação e benchmark.

O programa é o mesmo n-body do projeto, portado para C/MPI:

- decomposição 1-D por partículas: o rank `r` calcula as acelerações de `i ∈ [displs[r], displs[r]+counts[r])`, com `counts = N/P (+1 para os N%P primeiros)`;
- `MPI_Allgatherv` das **acelerações** a cada passo (3·N doubles = 24·N bytes no total; cada rank contribui com sua fatia);
- posições e velocidades replicadas em todos os ranks: a integração (O(N)) é feita redundantemente por todos, o que evita uma segunda comunicação por passo;
- leapfrog kick-drift-kick, softening de Plummer `r² = dx² + dy² + dz² + eps²`;
- energia com a mesma fórmula de `total_energy()`, somando pares `i<j` da fatia de cada rank, com `MPI_Reduce`.

## Caso de teste principal

| parâmetro | valor |
|---|---|
| preset | `galaxy` (`generate_spiral_galaxy`) |
| N | 5000 (3500 disco + 1500 bulbo) |
| steps | 200 |
| dt | 0.005 |
| eps | 0.05 |
| G | 1.0 |
| seed | 42 |

A condição inicial é gerada uma única vez pelo Python (`export_case.py`) e gravada em `entrada.in`. O cluster **não** regenera nada: ele lê exatamente o mesmo arquivo, por isso a comparação é corpo a corpo.

## Validação de corretude

O `export_case.py` também integra o mesmo caso localmente com um kernel Numba de 1 thread **sem fastmath**, na mesma ordem de soma do C (j crescente, j ≠ i). Esse resultado é gravado em `estado_local.txt` / `energia_local.txt` e serve de oráculo.

Comparação (`compare_states.py`) do estado final do cluster contra o oráculo, em 09/11/2026:

| execução | max\|dr\| | max\|dv\| | E0 rel | E1 rel |
|---|---:|---:|---:|---:|
| 8 ranks (`estado_final_p8.txt`) | 0 | 0 | 4,5e-14 | 7,5e-14 |
| 40 ranks (`estado_final_p40.txt`) | 0 | 0 | 2,1e-14 | 9,2e-14 |

O estado final é **idêntico bit a bit** para qualquer P: cada aceleração é calculada inteira por um único rank, na mesma ordem. Só a energia difere nos últimos bits, porque o `MPI_Reduce` muda a ordem da soma entre ranks. O drift de energia é de 7,395e-07 em 200 passos nas três execuções.

## Resultados — speedup no próprio cluster (strong scaling)

A comparação justa de paralelismo é **o mesmo binário com 1 rank contra P ranks, no mesmo tipo de nó**. Speedup `S = t(1)/t(P)`, eficiência `E = S/P`.

### Caso principal (N=5000, 200 passos) — partição `fast`, nós c15 + c18

| ranks | nós | ms/passo | speedup | eficiência | evidência |
|---:|---|---:|---:|---:|---|
| 1 | c18 | 153,76 | 1,00× | 100% | `saida-1p-1151977.out` |
| 8 (4/nó) | c15+c18 | 21,83 | **7,04×** | 88% | `saida-fast-1151975.out` |
| 40 (20/nó) | c15+c18 | 6,25 | **24,6×** | 62% | `saida-full-1151993.out` |

Com 8 ranks, a fatia de cada um (625 linhas × 5000 colunas) ainda é grande frente ao `Allgatherv` de 120 KB, e a eficiência fica perto da ideal. Com 40 ranks cada rank calcula só 125 linhas, e a comunicação mais a barreira implícita do coletivo passam a pesar: a eficiência cai para 62%.

Também foi rodado N=10000 com 40 ranks: 22,18 ms/passo, com estado final idêntico bit a bit ao local. O arquivo `saida-full-1151994.out` ficou no cluster, na pasta `grupo1_n10000`, e não foi trazido para cá.

### Varredura de N (20 passos) — nós c3 + c4, 28/11/2026

Job `1155939` (`job_mpi_bench.sh`), 2 nós inteiros (Xeon E5-2650 v3 @ 2,30 GHz, 20 núcleos/40 threads cada), 20 ranks/nó, `--cpus-per-task=2`, todos os P no mesmo job, 13min47s. A partição `fast` não tinha 2 nós disponíveis (c18 sem resposta, c11 fora), então o job foi submetido na `slow` com `sbatch -p slow -o saida-bench-slow-%j.out job_mpi_bench.sh`. Evidência: `saida-bench-slow-1155939.out`; dados: `bench_results_slow_1155939.csv`.

| N | 1 rank (ms/passo) | 8 ranks | 20 ranks | 40 ranks (20 passos) | **40 ranks (execução longa)** |
|---:|---:|---|---|---|---|
| 500 | 2,38 | 0,829 ms (2,9×, 36%) | 0,301 ms (7,9×, 40%) | 0,325 ms (7,3×, 18%) | **0,294 ms (8,1×, 20%)** |
| 1000 | 9,40 | 1,432 ms (6,6×, 82%) | 0,809 ms (11,6×, 58%) | 0,847 ms (11,1×, 28%) | **0,620 ms (15,2×, 38%)** |
| 2000 | 37,51 | 5,163 ms (7,3×, 91%) | 4,574 ms (8,2×, 41%) | 2,665 ms (14,1×, 35%) | **1,651 ms (22,7×, 57%)** |
| 5000 | 234,89 | 31,12 ms (7,5×, 94%) | 15,37 ms (15,3×, 76%) | 10,40 ms (22,6×, 56%) | **7,957 ms (29,5×, 74%)** |
| 10000 | 940,29 | 123,46 ms (7,6×, 95%) | 55,56 ms (16,9×, 85%) | 29,57 ms (31,8×, 80%) | **29,55 ms (31,8×, 80%)** |
| 20000 | 3754,21 | 492,38 ms (7,6×, 95%) | 219,74 ms (17,1×, 85%) | 109,83 ms (34,2×, 85%) | **109,83 ms (34,2×, 85%)** |
| 50000 | 23513,65 | 3066,09 ms (7,7×, 96%) | 1362,39 ms (17,3×, 86%) | 683,68 ms (34,4×, 86%) | **683,51 ms (34,4×, 86%)** |
| colisão N=1100, 300 passos | 11,37 | 1,696 ms (6,7×, 84%) | 0,970 ms (11,7×, 59%) | 0,757 ms (15,0×, 38%) | — |

**Por que há duas colunas de 40 ranks.** Com 20 passos, a janela cronometrada em N pequeno dura só dezenas ou centenas de milissegundos, curta demais: repetindo com mais passos (2000 em N=500 e 1000, 1000 em N=2000, 500 em N=5000; jobs `1155980`/`1155981`), N=5000 cai de 10,40 para 7,96 ms. De N=10000 em diante as duas medidas coincidem. As colunas de 8 e 20 ranks vêm só das execuções de 20 passos e, em N≤2000, subestimam a eficiência.

Corretude nesse job: no caso N=50000, `estado_final_p1/p8/p20/p40.txt` têm o mesmo md5 (`e1959de1d630eb009501a4a4d088522d`), ou seja, são idênticos bit a bit; o drift de energia em 20 passos é de 1,5e-8.

Leitura:

- **Com 40 ranks, a eficiência cresce com N** (20% → 74% → 86% em N=500, 5000, 50000, execuções longas). O trabalho por rank cresce com N²/P e a comunicação com N, então a razão computação/comunicação melhora com N. É o comportamento esperado para a decomposição 1-D do O(N²).
- **Para N pequeno a eficiência com 40 ranks é baixa.** Em N=500 cada rank calcula 12–13 linhas, e o passo é dominado pela latência do coletivo.
- **Ressalva:** uma única execução por ponto.
- Uma varredura anterior (09/11, nós c5 + c14, N até 5000, `bench_results.csv` e `bench_results_20.csv`) rodou em nós compartilhados com outros jobs e `--cpus-per-task=1`; foi substituída por esta.

## Comparação com a máquina local (i7-14700K, 28 threads)

O Numba local é outro modelo de paralelismo (memória compartilhada, sem rede) e outro compilador (LLVM com `fastmath`, AVX2/FMA; o C foi compilado com `-O2`, sem `-march=native`). Os números abaixo servem de contexto, não de speedup de MPI. Todos vêm de `bench_local_numba.py`: mesmo `entrada.in`, N=5000, 200 passos, com warmup.

| backend | threads/ranks | ms/passo | speedup vs 1 thread do mesmo backend |
|---|---:|---:|---:|
| Numba local, 1 thread | 1 | 57,89 | 1,00× |
| Numba local | 8 | 16,51 | 3,51× (44%) |
| Numba local | 28 | 6,07 | 9,54× (34%) |
| C/MPI cluster (`fast`) | 40 | 6,25 | 24,6× (62%) vs 1 rank |

- Nessa medição (09/11, `c15`+`c18`), 40 ranks e 28 threads **empatam** em N=5000 (6,25 contra 6,07 ms/passo). A comparação em vários N e nas duas gerações de Xeon está na seção seguinte.
- A escalabilidade do cluster (62% de eficiência em 40 ranks) é bem melhor que a do Numba local (34% em 28 threads). O i7-14700K tem 8 P-cores (16 threads) e 12 E-cores, mais lentos. Com o `prange` estático, os blocos dos E-cores terminam por último, e o hyperthreading dos P-cores rende pouco num kernel limitado por ponto flutuante.
- Caso longo (colisão N=1100, 300 passos): cluster com 40 ranks (c3 + c4, job `1155939`) em 0,227 s, contra **~0,45 s** do Numba local de 28 threads (medido com JIT já aquecido, `run_fast` com `backend="numba"`). Ou seja, o cluster fica ~2× à frente. Uma versão anterior deste README citava 1,26 s para o Numba local, mas essa medição incluía a compilação JIT de `total_energy_numba`.

## Gerações de Xeon e ponto de cruzamento com a máquina local (28/11/2026)

**Gerações de Xeon.** A diferença de desempenho entre nós vem do processador, não da partição: a `slow` mistura E5-2650 v3 (`c3`, `c4`) e E5-2630 v4 (`c12`, `c17`), e o `c15` da `fast` é v4. Mesmo binário e mesma entrada:

| N, 1 rank (ms/passo) | `c3`: E5-2650 **v3** (`slow`) | `c12`: E5-2630 **v4** (`slow`) | `c17`: E5-2630 **v4** (`slow`) | `c15`: E5-2630 **v4** (`fast`) |
|---:|---:|---:|---:|---:|
| 5000 | 235,0 | 189,6* | 153,7 | 153,8 |
| 20000 | 3762 | 2464 | 2462 | 2464 |

Por núcleo o v4 é 1,53× mais rápido (1 rank) e 1,36× com 20 ranks no nó, porque sob carga o v3 mantém clock maior (≈2,6 contra 2,4 GHz; com 1 rank, ≈2,9 e ≈3,0 GHz). A diferença é, portanto, de trabalho por ciclo; uma hipótese não testada é a divisão e a raiz quadrada mais rápidas do v4 (Broadwell contra Haswell), que dominam o laço interno. \*O `c12` demora a subir o clock (2,2–2,5 GHz no início): iguala os outros v4 em execuções longas, mas fica mais lento nas curtas.

**Contra a máquina local (i7-14700K, Numba 28 threads).** ms por passo; no cluster, 40 ranks em 2 nós (4 Xeons), execuções longas. No i7, "frio" é a primeira de 5 repetições seguidas e "sustentado" é a mediana delas.

| N | i7 frio | i7 sustentado | Cluster v3, 40 ranks | Cluster v4, 40 ranks |
|---:|---:|---:|---:|---:|
| 500 | 0,16 | 0,16 | 0,29 | 0,39 |
| 1000 | 0,27 | 0,39 | 0,62 | 0,64 |
| 2000 | 0,95 | 1,21 | 1,65 | 1,72 |
| 5000 | 5,75 | 7,06 | 7,96 | 7,10 |
| 10000 | 22,20 | 28,91 | 29,55 | 24,50 |
| 20000 | 87,80 | 113,8 | 109,8 | 90,36 |
| 50000 | 555,8 | 729,9 | 683,5 | 515,7 |
| 100000 | 2433,0 | 3006,1 | não medido | 2124,6 |

O i7 fica mais lento ao longo das repetições (N=50000: 556 → 770 ms, +38%), provavelmente por limite de potência, e por isso o ponto de cruzamento é uma faixa:

| | Contra o i7 frio | Contra o i7 sustentado |
|---|---|---|
| Cluster **v4** | i7 à frente até ~10 mil; empate em ~20 mil; cluster à frente a partir de 50 mil | empate em ~5 mil; **cluster à frente a partir de 10 mil** |
| Cluster **v3** | i7 à frente em todos os N medidos | i7 à frente até 5 mil; equivalentes de 10 mil em diante (±6%) |

- Há dados dos dois lados até 100 mil corpos (v4) e até 50 mil (v3).
- Um único i7 supera um nó com 2 Xeons (N=20000: 114 ms sustentado contra 160 ms no `c15` com 20 ranks); são precisos 2 nós para alcançá-lo em N grande.
- O cluster escala muito melhor (86% de eficiência em 40 ranks contra 34% do Numba em 28 threads, §4.3), o que compensa núcleos mais lentos quando N esconde a comunicação.
- O par v4 usado (`c12`+`c17`) inclui o `c12`; a execução anterior de 200 passos em `c15`+`c18` foi ~10% mais rápida em N=5000 e 10000 (6,25 e 22,18 ms).

Como foi medido (arquivos em `geracoes/`):

| arquivo | conteúdo |
|---|---|
| `saida-1node-*.out` (`job_onenode.sh`) | 1 nó inteiro (`c3`, `c12`, `c15`), 1/8/20 ranks, 3 repetições, N=5000 e 20000 |
| `freq-*.out` (`freq_probe.sh`) | amostras de clock em `c12`, `c15`, `c4`, `c17` |
| `saida-bench-v4-1155978.out` | varredura completa em `c12`+`c17`, com a referência de 1 rank fixada no `c17` (`--host c17:20`) |
| `saida-bench-v4-100k-1155979.out` | N=100000, 40 ranks (entrada gerada à parte, fora do `export_bench_inputs.py`) |
| `saida-long40-v3-1155980.out`, `saida-long40-v4-1155981.out` | 40 ranks com mais passos, em `c3`+`c4` e `c12`+`c17` |
| `local_numba_reps.py` / `.json` | Numba local, 5 repetições intercaladas por tamanho |

## Enviar, compilar e rodar

Da raiz do repositório (troque `SEU_USUARIO` pelo seu login do cluster):

```powershell
ssh SEU_USUARIO@openhpc.ufscar.br "mkdir -p grupo1"
scp cluster/job_mpi.sh cluster/nbody_mpi.c cluster/entrada.in SEU_USUARIO@openhpc.ufscar.br:grupo1/
ssh SEU_USUARIO@openhpc.ufscar.br "cd grupo1 && sed -i 's/\r$//' job_mpi.sh && bash job_mpi.sh"
```

- É `bash`, **não** `sbatch`: os nós de computação não têm os cabeçalhos do C, então o script compila no nó de login e depois chama o `sbatch` sozinho. Sucesso = última linha `Submitted batch job N`.
- O `sed` corrige as quebras de linha do Windows.
- Variantes:
  - `job_mpi_fast.sh`: partição `fast`;
  - `job_mpi_full.sh`: 2 nós × 20 ranks, mantendo `--cpus-per-task=2`;
  - `job_mpi_bench.sh`: varredura de N (500 a 50000) e P (1, 8, 20, 40) na `fast`, imprime CSV.

Acompanhar e trazer os resultados:

```powershell
ssh SEU_USUARIO@openhpc.ufscar.br "squeue -u SEU_USUARIO"
scp "SEU_USUARIO@openhpc.ufscar.br:grupo1/saida-*.out" cluster/
scp "SEU_USUARIO@openhpc.ufscar.br:grupo1/estado_final_p8.txt" cluster/
.venv312\Scripts\python cluster/compare_states.py cluster/estado_local.txt cluster/estado_final_p8.txt
```

Varredura de N (benchmark): `fast`, 2 nós inteiros, 20 ranks/nó com `--cpus-per-task=2`, N = 500, 1000, 2000, 5000, 10000, 20000 e 50000 (20 passos) mais o caso longo, cada um com 1, 8, 20 e 40 ranks no mesmo job. Tempo estimado de ~10 min (limite de 30 min), quase todo no caso N=50000 com 1 rank.

```powershell
.venv312\Scripts\python cluster/export_bench_inputs.py
ssh SEU_USUARIO@openhpc.ufscar.br "mkdir -p grupo1_bench_fast"
scp cluster/bench_inputs/bench_*.in cluster/nbody_mpi.c cluster/job_mpi_bench.sh SEU_USUARIO@openhpc.ufscar.br:grupo1_bench_fast/
ssh SEU_USUARIO@openhpc.ufscar.br "cd grupo1_bench_fast && sed -i 's/\r$//' job_mpi_bench.sh && bash job_mpi_bench.sh"
```

Depois que o job sair do `squeue`:

```powershell
scp "SEU_USUARIO@openhpc.ufscar.br:grupo1_bench_fast/saida-bench-fast-*.out" cluster/
```

## Configuração do job (o que não mexer)

- **Estado da `fast` em 28/11/2026:** o `c11` estava fora e o `c18`, embora listado como livre, não conseguia iniciar os daemons do MPI (job `1155976`, estouro de tempo). Até isso ser resolvido, jobs de 2 nós na `fast` não rodam; use a `slow` fixando nós iguais (`sbatch -p slow -w c3,c4 ...`).

- `--cpus-per-task=2`: um núcleo físico por processo (os nós mostram 40 CPUs, mas são 20 núcleos com hyperthreading).
- `-p normal,slow` e `--exclude=c23`: configuração oficial (o c23 tem 96 CPUs e desbalancearia). Em 09/11/2026 a `normal,slow` estava 100% alocada e a validação foi feita na `fast` (c15/c18).
- `export OMPI_MCA_btl_tcp_if_include=200.18.104.0/24` e `OMPI_MCA_oob_tcp_if_include`: sem essas duas linhas, o MPI trava na primeira mensagem entre máquinas.

## Regerar o caso / teste serial local

```powershell
.venv312\Scripts\python cluster/export_case.py --preset galaxy --N 5000 --steps 200
```

Isso reescreve `entrada.in`, `estado_local.txt`, `energia_local.txt` e `caso.json`.

Com gcc (WSL serve), o mesmo `nbody_mpi.c` compila sem MPI, por meio de stubs do bloco `#ifdef NO_MPI`:

```bash
gcc -DNO_MPI -O2 -o nbody_mpi_serial nbody_mpi.c -lm
./nbody_mpi_serial
python compare_states.py estado_local.txt estado_final_p1.txt
```
