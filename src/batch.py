"""Run many run_main.py jobs in parallel (each with a few torch threads).

Usage:
    python src/batch.py --plan p1_main --parallel 3 --threads 3
"""
import argparse
import itertools
import os
import subprocess
import sys
import time

PY = sys.executable


def plan(name):
    jobs = []
    if name == "p1_main":
        for net, ks in [("hanoi", [4, 7]), ("net3", [6, 11])]:
            for k, s in itertools.product(ks, range(5)):
                jobs.append(["--network", net, "--k", str(k), "--seed", str(s), "--tag", "main"])
    elif name == "p1_sweep":
        for net, ks in [("hanoi", [2, 3, 5, 10, 15, 20]), ("net3", [3, 4, 8, 15, 20, 30])]:
            for k, s in itertools.product(ks, range(3)):
                jobs.append(["--network", net, "--k", str(k), "--seed", str(s), "--tag", "sweep",
                             "--models", "mlp,sage"])
    else:
        raise ValueError(name)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    env = {**os.environ, "LS_THREADS": str(a.threads), "OMP_NUM_THREADS": str(a.threads)}
    os.makedirs("results/logs", exist_ok=True)
    pending = plan(a.plan)
    # Longest jobs (net3) first for better packing.
    pending.sort(key=lambda j: (j[1] != "net3", j))
    running, t0, done = [], time.time(), 0
    total = len(pending)
    while pending or running:
        while pending and len(running) < a.parallel:
            j = pending.pop(0)
            log = open(f"results/logs/{a.plan}_{'_'.join(j[1::2][:3])}.log", "w")
            p = subprocess.Popen([PY, "-W", "ignore", "src/run_main.py", *j, "--epochs", str(a.epochs)],
                                 stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((p, j, log))
        time.sleep(5)
        for p, j, log in list(running):
            if p.poll() is not None:
                log.close()
                running.remove((p, j, log))
                done += 1
                print(f"[{done}/{total}] {' '.join(j[:6])} exit={p.returncode} "
                      f"elapsed={(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
