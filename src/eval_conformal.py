"""Conformal evaluation over saved model probabilities.

For every results/probs/<tag>_*.npz file matching the filters, compute split-conformal
prediction sets (LAC / APS / RAPS, with and without graph diffusion) at several alpha
levels and append one JSON record per configuration to results/conformal.jsonl.

Usage:
    python src/eval_conformal.py --tag main
"""
import argparse
import glob
import json
import os
import re

import numpy as np

from common import Net
from conformal import run_conformal, tune_diffusion

PAT = re.compile(r"(?P<tag>[^_]+)_(?P<net>[a-z0-9]+)_k(?P<k>\d+)_s(?P<seed>\d+)_n(?P<noise>[\d.]+)_f(?P<fail>\d+)_j(?P<jit>[\d.]+)_(?P<model>[a-z]+)\.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--alphas", default="0.05,0.1,0.2")
    ap.add_argument("--methods", default="lac,aps,raps")
    ap.add_argument("--out", default="results/conformal.jsonl")
    a = ap.parse_args()

    nets = {}
    files = sorted(glob.glob(f"results/probs/{a.tag}_*.npz"))
    for fp in files:
        m = PAT.match(os.path.basename(fp))
        if not m:
            continue
        g = m.groupdict()
        net = nets.setdefault(g["net"], Net(g["net"]))
        z = np.load(fp)
        for alpha in map(float, a.alphas.split(",")):
            for method in a.methods.split(","):
                lam = tune_diffusion(z["P_val"], z["y_val"], net, alpha, method, seed=int(g["seed"]))
                for diff in sorted({0.0, lam}):
                    res, sets = run_conformal(z["P_cal"], z["y_cal"], z["P_test"], z["y_test"], net,
                                              alpha, method, diff, seed=int(g["seed"]))
                    rec = {"tag": g["tag"], "network": g["net"], "k": int(g["k"]), "seed": int(g["seed"]),
                           "noise": float(g["noise"]), "fail_sensor": int(g["fail"]), "jitter": float(g["jit"]),
                           "model": g["model"], "alpha": alpha, "method": method,
                           "diffusion": diff, "diffusion_tuned": diff == lam and lam > 0, **res}
                    with open(a.out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
        print("done", os.path.basename(fp), flush=True)


if __name__ == "__main__":
    main()
