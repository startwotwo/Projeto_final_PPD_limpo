"""
Deploy worker MPI manual via SSH (1×, não por frame)
Uso:
  python scripts/deploy_mpi_manual.py --hosts hosts_manual.json
  # ou manual no worker:
  # CachyOS: python -m src.mpi_manual_worker --port 5000 --threads 8
"""
import json, pathlib, socket, subprocess, sys, time


def wait_port(host, port, timeout=20.0):
    """Espera o worker abrir a porta TCP (numba compila no start)."""
    t0=time.time()
    while time.time()-t0 < timeout:
        try:
            socket.create_connection((host, port), timeout=2).close()
            return True
        except OSError:
            time.sleep(0.5)
    return False

def deploy_one(host_cfg):
    host=host_cfg["host"]; port=host_cfg.get("port",5000)
    if host in ("localhost","127.0.0.1","::1"):
        print(f"[deploy] {host} local, pula SSH")
        return True
    # ssh_port separado da porta do worker (antes caía na porta 5000 do worker)
    user=host_cfg.get("user","user"); ssh_port=host_cfg.get("ssh_port",22)
    python=host_cfg.get("python","python")
    workdir=host_cfg.get("workdir","~/projetoPPD")
    threads=host_cfg.get("threads",8)
    if wait_port(host, port, timeout=1):
        print(f"[deploy] {host}:{port} já tem worker escutando, pula")
        return True
    # cd no projeto (senão `-m src...` não acha o pacote); nohup + setsid sobrevive ao fim do ssh
    remote_cmd=(f"cd {workdir} && nohup setsid {python} -m src.mpi_manual_worker --port {port} "
                f"--threads {threads} > /tmp/mpi_worker.log 2>&1 < /dev/null & echo $!")
    cmd=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","-p",str(ssh_port), f"{user}@{host}", remote_cmd]
    print(f"[deploy] ssh {user}@{host} -p {ssh_port} -> worker :{port} ({threads}t)")
    try:
        proc=subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if proc.returncode==0:
            print(f"  pid {proc.stdout.strip()} (log em /tmp/mpi_worker.log no worker); esperando :{port}...")
            if wait_port(host, port):
                print(f"  ok, worker escutando em {host}:{port}")
                return True
            print(f"  worker não abriu a porta; veja: ssh -p {ssh_port} {user}@{host} cat /tmp/mpi_worker.log")
            return False
        else:
            print(f"  fail {proc.stderr[:300]}")
            return False
    except Exception as e:
        print(f"  erro {e}")
        return False

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--hosts", default="hosts_manual.json")
    args=p.parse_args()
    hosts=json.loads(pathlib.Path(args.hosts).read_text(encoding="utf-8"))
    for h in hosts:
        deploy_one(h)
    print("Feito. Teste com: python -m src.nbody_mpi_manual --hosts hosts_manual.json --N 5000 --steps 2")
