"""Numba local (28 threads), mesmos N/dt/eps/seed do cluster, 5 repeticoes intercaladas."""
import json
import statistics as st
import sys

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT)
import run_benchmarks as rb  # noqa: E402

NS = {500: 20, 1000: 20, 2000: 20, 5000: 20, 10000: 20, 20000: 20, 50000: 20, 100000: 10}
REPS = 5
cf, _, tag = rb.runner._get_backends("numba")
assert tag == "numba"
data = {n: rb.generate_preset("galaxy", n)[:3] for n in NS}
res = {n: [] for n in NS}
for rep in range(REPS):
    for n, steps in NS.items():
        pos, vel, m = data[n]
        cf(pos, m, 1.0, rb.EPS)
        t = rb.leapfrog_time(cf, pos, vel, m, steps)
        res[n].append(t / steps * 1000)
        print(f"rep {rep+1} N={n} {res[n][-1]:.3f} ms", flush=True)
print("\nN  mediana  min  max")
for n in NS:
    print(f"{n:7d} {st.median(res[n]):10.3f} {min(res[n]):10.3f} {max(res[n]):10.3f}")
json.dump({str(n): v for n, v in res.items()}, open(sys.argv[1], "w"), indent=1)
