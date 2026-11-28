/*
 * nbody_mpi.c - N-body gravitacional com MPI
 * ==========================================
 * Mesma fisica dos backends Python (src/nbody_numba.py, src/nbody_mpi_manual.py):
 *   - decomposicao 1-D por particulas (cada rank calcula uma fatia de i)
 *   - MPI_Allgatherv das aceleracoes a cada step
 *   - leapfrog kick-drift-kick
 *   - softening Plummer: r2 = dx^2 + dy^2 + dz^2 + eps^2
 *
 * Compilar:  mpicc -O2 -o nbody_mpi nbody_mpi.c -lm
 * Rodar:     mpirun -n 8 ./nbody_mpi
 * Entrada:   entrada.in (mesma pasta; formato descrito no README)
 * Saida:     estado_final_p<P>.txt e energia_p<P>.txt
 *
 * Para testar sem MPI (serial, so para validacao local):
 *   gcc -DNO_MPI -O2 -o nbody_mpi_serial nbody_mpi.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

#ifdef NO_MPI
/* ------------------------------------------------------------------
 * Stubs minimos de MPI para compilar/rodar serialmente com gcc -DNO_MPI.
 * Nao fazem parte do programa do cluster; servem so para validar a
 * fisica e o formato de entrada/saida na maquina local.
 * ------------------------------------------------------------------ */
#include <time.h>
typedef int MPI_Comm;
typedef int MPI_Datatype;
typedef int MPI_Op;
#define MPI_COMM_WORLD 0
#define MPI_DOUBLE 0
#define MPI_SUM 0
#define MPI_BYTE 0
#define MPI_LONG 0
#define MPI_INT 0
static int MPI_Init(int *argc, char ***argv) { (void)argc; (void)argv; return 0; }
static int MPI_Comm_rank(MPI_Comm comm, int *rank) { (void)comm; *rank = 0; return 0; }
static int MPI_Comm_size(MPI_Comm comm, int *size) { (void)comm; *size = 1; return 0; }
static int MPI_Bcast(void *buffer, int count, MPI_Datatype datatype, int root, MPI_Comm comm) {
    (void)buffer; (void)count; (void)datatype; (void)root; (void)comm; return 0;
}
static int MPI_Allgatherv(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                          void *recvbuf, const int *recvcounts, const int *displs,
                          MPI_Datatype recvtype, MPI_Comm comm) {
    (void)recvcounts; (void)displs; (void)recvtype; (void)comm;
    if (sendtype == MPI_DOUBLE)
        memcpy(recvbuf, sendbuf, (size_t)sendcount * sizeof(double));
    else
        memcpy(recvbuf, sendbuf, (size_t)sendcount);
    return 0;
}
static int MPI_Reduce(const void *sendbuf, void *recvbuf, int count, MPI_Datatype datatype,
                      MPI_Op op, int root, MPI_Comm comm) {
    (void)datatype; (void)op; (void)root; (void)comm;
    memcpy(recvbuf, sendbuf, (size_t)count * sizeof(double));
    return 0;
}
static int MPI_Barrier(MPI_Comm comm) { (void)comm; return 0; }
static int MPI_Abort(MPI_Comm comm, int code) { (void)comm; exit(code); }
static int MPI_Finalize(void) { return 0; }
static double MPI_Wtime(void) { return (double)clock() / (double)CLOCKS_PER_SEC; }
#else
#include <mpi.h>
#endif

typedef struct {
    long n;
    int steps;
    double dt;
    double eps;
    double G;
} Params;

static void fatal(const char *msg) {
    fprintf(stderr, "ERRO: %s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 1);
    exit(1);
}

static void *xmalloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fatal("sem memoria");
    return p;
}

/* ------------------------------------------------------------------
 * Leitura de entrada.in
 * ------------------------------------------------------------------ */
static void read_input(const char *path, Params *p,
                       double **pos_out, double **vel_out, double **mass_out) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "ERRO: nao foi possivel abrir '%s'\n", path);
        MPI_Abort(MPI_COMM_WORLD, 1);
        exit(1);
    }

    char line[8192];
    int in_data = 0;
    int have_n = 0, have_steps = 0, have_dt = 0, have_eps = 0, have_G = 0;
    long n = 0, k = 0;
    int steps = 0;
    double dt = 0.0, eps = 0.0, G = 0.0;
    double *pos = NULL, *vel = NULL, *mass = NULL;

    while (fgets(line, (int)sizeof line, f)) {
        char *s = line;
        while (*s == ' ' || *s == '\t') s++;
        if (*s == '\0' || *s == '\n' || *s == '\r' || *s == '#') continue;

        if (!in_data) {
            if (strncmp(s, "DATA", 4) == 0) { in_data = 1; continue; }
            char key[64];
            double val;
            if (sscanf(s, "%63s %lf", key, &val) != 2) {
                fprintf(stderr, "ERRO: linha de cabecalho invalida: %s", line);
                MPI_Abort(MPI_COMM_WORLD, 1);
                exit(1);
            }
            if (strcmp(key, "N") == 0) { n = (long)val; have_n = 1; }
            else if (strcmp(key, "steps") == 0) { steps = (int)val; have_steps = 1; }
            else if (strcmp(key, "dt") == 0) { dt = val; have_dt = 1; }
            else if (strcmp(key, "eps") == 0) { eps = val; have_eps = 1; }
            else if (strcmp(key, "G") == 0) { G = val; have_G = 1; }
            else {
                fprintf(stderr, "ERRO: chave desconhecida no cabecalho: '%s'\n", key);
                MPI_Abort(MPI_COMM_WORLD, 1);
                exit(1);
            }
            continue;
        }

        if (!have_n || n <= 0) fatal("N invalido antes dos dados");
        if (pos == NULL) {
            pos = (double *)xmalloc((size_t)n * 3 * sizeof(double));
            vel = (double *)xmalloc((size_t)n * 3 * sizeof(double));
            mass = (double *)xmalloc((size_t)n * sizeof(double));
        }
        double x, y, z, vx, vy, vz, m;
        if (sscanf(s, "%lf %lf %lf %lf %lf %lf %lf",
                   &x, &y, &z, &vx, &vy, &vz, &m) != 7) {
            fprintf(stderr, "ERRO: linha de dados invalida: %s", line);
            MPI_Abort(MPI_COMM_WORLD, 1);
            exit(1);
        }
        if (k >= n) fatal("mais corpos do que o N declarado");
        pos[3 * k + 0] = x;
        pos[3 * k + 1] = y;
        pos[3 * k + 2] = z;
        vel[3 * k + 0] = vx;
        vel[3 * k + 1] = vy;
        vel[3 * k + 2] = vz;
        mass[k] = m;
        k++;
    }
    fclose(f);

    if (!in_data || !have_n || !have_steps || !have_dt || !have_eps || !have_G)
        fatal("cabecalho incompleto (precisa de N, steps, dt, eps, G e DATA)");
    if (k != n)
        fatal("numero de linhas de dados diferente do N declarado");
    if (n > (long)INT_MAX)
        fatal("N grande demais para esta versao (int)");
    if (steps <= 0 || dt <= 0.0 || eps < 0.0 || G <= 0.0)
        fatal("parametros fisicos invalidos (steps>0, dt>0, eps>=0, G>0)");

    p->n = n;
    p->steps = steps;
    p->dt = dt;
    p->eps = eps;
    p->G = G;
    *pos_out = pos;
    *vel_out = vel;
    *mass_out = mass;
}

/* ------------------------------------------------------------------
 * Forcas: mesma ordem de soma do Python (j crescente, j != i)
 * ------------------------------------------------------------------ */
static void forces_slice(const double *pos, const double *mass, int N,
                         int i0, int i1, double G, double eps2, double *out) {
    for (int i = i0; i < i1; ++i) {
        double xi = pos[3 * i + 0];
        double yi = pos[3 * i + 1];
        double zi = pos[3 * i + 2];
        double ax = 0.0, ay = 0.0, az = 0.0;
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            double dx = pos[3 * j + 0] - xi;
            double dy = pos[3 * j + 1] - yi;
            double dz = pos[3 * j + 2] - zi;
            double r2 = dx * dx + dy * dy + dz * dz + eps2;
            double inv_r = 1.0 / sqrt(r2);
            double inv_r3 = inv_r * inv_r * inv_r;
            double s = G * mass[j] * inv_r3;
            ax += s * dx;
            ay += s * dy;
            az += s * dz;
        }
        out[3 * (i - i0) + 0] = ax;
        out[3 * (i - i0) + 1] = ay;
        out[3 * (i - i0) + 2] = az;
    }
}

/* ------------------------------------------------------------------
 * Energia: cada rank soma os pares i<j com i na sua fatia.
 * Mesma formula de total_energy(): Epot = -sum_{i<j} G mi mj / r.
 * ------------------------------------------------------------------ */
static void energy_slice(const double *pos, const double *vel, const double *mass,
                         int N, int i0, int i1, double G, double eps2,
                         double *ekin, double *epot) {
    double ek = 0.0, ep = 0.0;
    for (int i = i0; i < i1; ++i) {
        double vx = vel[3 * i + 0];
        double vy = vel[3 * i + 1];
        double vz = vel[3 * i + 2];
        ek += 0.5 * mass[i] * (vx * vx + vy * vy + vz * vz);

        double xi = pos[3 * i + 0];
        double yi = pos[3 * i + 1];
        double zi = pos[3 * i + 2];
        for (int j = i + 1; j < N; ++j) {
            double dx = pos[3 * j + 0] - xi;
            double dy = pos[3 * j + 1] - yi;
            double dz = pos[3 * j + 2] - zi;
            double r2 = dx * dx + dy * dy + dz * dz + eps2;
            ep -= G * mass[i] * mass[j] / sqrt(r2);
        }
    }
    *ekin = ek;
    *epot = ep;
}

static void write_state(const char *path, int N, const double *pos,
                        const double *vel, const double *mass) {
    FILE *f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "ERRO: nao foi possivel criar '%s'\n", path);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return;
    }
    fprintf(f, "# nbody_mpi final state\n");
    fprintf(f, "N %d\n", N);
    fprintf(f, "DATA\n");
    fprintf(f, "# x y z vx vy vz mass\n");
    for (int i = 0; i < N; ++i) {
        fprintf(f, "%.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                pos[3 * i + 0], pos[3 * i + 1], pos[3 * i + 2],
                vel[3 * i + 0], vel[3 * i + 1], vel[3 * i + 2], mass[i]);
    }
    fclose(f);
}

int main(int argc, char **argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Params p;
    memset(&p, 0, sizeof p);
    double *pos = NULL, *vel = NULL, *mass = NULL;

    if (rank == 0) {
        read_input("entrada.in", &p, &pos, &vel, &mass);
    }
    MPI_Bcast(&p.n, 1, MPI_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&p.steps, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&p.dt, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&p.eps, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&p.G, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int N = (int)p.n;
    if (rank != 0) {
        pos = (double *)xmalloc((size_t)N * 3 * sizeof(double));
        vel = (double *)xmalloc((size_t)N * 3 * sizeof(double));
        mass = (double *)xmalloc((size_t)N * sizeof(double));
    }
    MPI_Bcast(pos, 3 * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(vel, 3 * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(mass, N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* Decomposicao 1-D balanceada (mesma do Python) */
    int *counts = (int *)xmalloc((size_t)size * sizeof(int));
    int *displs = (int *)xmalloc((size_t)size * sizeof(int));
    int *scounts = (int *)xmalloc((size_t)size * sizeof(int));
    int *sdispls = (int *)xmalloc((size_t)size * sizeof(int));
    int base = N / size, rem = N % size, off = 0;
    for (int r = 0; r < size; ++r) {
        counts[r] = base + (r < rem ? 1 : 0);
        displs[r] = off;
        off += counts[r];
        scounts[r] = counts[r] * 3;
        sdispls[r] = displs[r] * 3;
    }
    int i0 = displs[rank];
    int i1 = i0 + counts[rank];

    double *accel = (double *)xmalloc((size_t)N * 3 * sizeof(double));
    double *acc_local = (double *)xmalloc((size_t)(3 * counts[rank]) * sizeof(double));
    double eps2 = p.eps * p.eps;
    double half_dt = 0.5 * p.dt;

    /* Aceleracao inicial (fora do cronometro, como no Python) */
    forces_slice(pos, mass, N, i0, i1, p.G, eps2, acc_local);
    MPI_Allgatherv(acc_local, 3 * counts[rank], MPI_DOUBLE,
                   accel, scounts, sdispls, MPI_DOUBLE, MPI_COMM_WORLD);

    /* Energia inicial */
    double ek0 = 0.0, ep0 = 0.0, ek0_tot = 0.0, ep0_tot = 0.0;
    energy_slice(pos, vel, mass, N, i0, i1, p.G, eps2, &ek0, &ep0);
    MPI_Reduce(&ek0, &ek0_tot, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&ep0, &ep0_tot, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    /* Leapfrog kick-drift-kick */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int step = 0; step < p.steps; ++step) {
        for (int i = 0; i < N; ++i) {
            vel[3 * i + 0] += accel[3 * i + 0] * half_dt;
            vel[3 * i + 1] += accel[3 * i + 1] * half_dt;
            vel[3 * i + 2] += accel[3 * i + 2] * half_dt;
            pos[3 * i + 0] += vel[3 * i + 0] * p.dt;
            pos[3 * i + 1] += vel[3 * i + 1] * p.dt;
            pos[3 * i + 2] += vel[3 * i + 2] * p.dt;
        }
        forces_slice(pos, mass, N, i0, i1, p.G, eps2, acc_local);
        MPI_Allgatherv(acc_local, 3 * counts[rank], MPI_DOUBLE,
                       accel, scounts, sdispls, MPI_DOUBLE, MPI_COMM_WORLD);
        for (int i = 0; i < N; ++i) {
            vel[3 * i + 0] += accel[3 * i + 0] * half_dt;
            vel[3 * i + 1] += accel[3 * i + 1] * half_dt;
            vel[3 * i + 2] += accel[3 * i + 2] * half_dt;
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    /* Energia final */
    double ek1 = 0.0, ep1 = 0.0, ek1_tot = 0.0, ep1_tot = 0.0;
    energy_slice(pos, vel, mass, N, i0, i1, p.G, eps2, &ek1, &ep1);
    MPI_Reduce(&ek1, &ek1_tot, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&ep1, &ep1_tot, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    double elapsed = t1 - t0;
    double ms_step = 1000.0 * elapsed / (double)p.steps;

    if (rank == 0) {
        double e0 = ek0_tot + ep0_tot;
        double e1 = ek1_tot + ep1_tot;
        double drift = fabs(e1 - e0) / fmax(1e-300, fabs(e0));

        char fstate[256], fenergy[256];
        snprintf(fstate, sizeof fstate, "estado_final_p%d.txt", size);
        snprintf(fenergy, sizeof fenergy, "energia_p%d.txt", size);
        write_state(fstate, N, pos, vel, mass);

        FILE *fe = fopen(fenergy, "w");
        if (!fe) {
            fprintf(stderr, "ERRO: nao foi possivel criar '%s'\n", fenergy);
            MPI_Abort(MPI_COMM_WORLD, 1);
        } else {
            fprintf(fe, "N %d\n", N);
            fprintf(fe, "steps %d\n", p.steps);
            fprintf(fe, "dt %.17g\n", p.dt);
            fprintf(fe, "eps %.17g\n", p.eps);
            fprintf(fe, "G %.17g\n", p.G);
            fprintf(fe, "procs %d\n", size);
            fprintf(fe, "E0_kin %.17g\n", ek0_tot);
            fprintf(fe, "E0_pot %.17g\n", ep0_tot);
            fprintf(fe, "E0_tot %.17g\n", e0);
            fprintf(fe, "E1_kin %.17g\n", ek1_tot);
            fprintf(fe, "E1_pot %.17g\n", ep1_tot);
            fprintf(fe, "E1_tot %.17g\n", e1);
            fprintf(fe, "drift %.17g\n", drift);
            fprintf(fe, "elapsed_s %.17g\n", elapsed);
            fprintf(fe, "ms_per_step %.17g\n", ms_step);
            fclose(fe);
        }

        printf("[nbody_mpi] N=%d steps=%d procs=%d\n", N, p.steps, size);
        printf("[nbody_mpi] E0_tot=%.12e  E1_tot=%.12e  drift=%.3e\n", e0, e1, drift);
        printf("[nbody_mpi] tempo=%.6f s  %.3f ms/step\n", elapsed, ms_step);
        printf("[nbody_mpi] arquivos: %s  %s\n", fstate, fenergy);
        fflush(stdout);
    }

    free(counts);
    free(displs);
    free(scounts);
    free(sdispls);
    free(accel);
    free(acc_local);
    free(pos);
    free(vel);
    free(mass);

    MPI_Finalize();
    return 0;
}
