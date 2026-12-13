"""Paper 2: wall-clock cost of on-device recalibration.

Recalibration = one forward pass of the deployed (INT8-D) ONNX model over the simulated
calibration set (3,000 scenarios), LAC scores of the true nodes, and one quantile.
Measured with a single intra-op thread (edge-like), median of 20 repetitions, seed-0 models.

Usage:  python src/measure_recal.py   -> results/recal_time.jsonl
"""
import json
import time

import numpy as np
import torch

from common import Net, load_data, split_indices
from conformal import _qhat
from run_edge import make_model, session, softmax
from run_main import build


def main():
    out = open("results/recal_time.jsonl", "w")
    for net_name, k in (("hanoi", 4), ("hanoi", 7), ("net3", 6), ("net3", 11)):
        net = Net(net_name)
        D = load_data(net_name, jitter=0.05)
        sp = split_indices(len(D["y"]), 0)
        for name in ("mlp", "gcn", "sage"):
            ck = torch.load(f"results/models/{net_name}_k{k}_s0_{name}.pt", weights_only=False)
            _, sel = make_model(name, net, k)
            cal = build(net, D, sp["cal"], list(ck["sensors"]), ck["noise"], ck["scale"], np.random.default_rng(1000))
            X, y = cal[sel], cal[2]
            for prec in ("fp32", "int8d"):
                s = session(f"results/onnx/{net_name}_k{k}_s0_{name}_{prec}.onnx", 1)
                inp = s.get_inputs()[0].name
                ts = []
                for rep in range(21):
                    t0 = time.perf_counter()
                    P = softmax(np.concatenate([s.run(None, {inp: X[i:i + 256]})[0] for i in range(0, len(X), 256)]))
                    q = _qhat(1.0 - P[np.arange(len(y)), y], 0.1)
                    ts.append(time.perf_counter() - t0)
                rec = {"network": net_name, "k": k, "model": name, "precision": prec, "n_cal": int(len(y)),
                       "recal_ms": 1000 * float(np.median(ts[1:])), "qhat": q}
                out.write(json.dumps(rec) + "\n")
                print(rec, flush=True)
    out.close()


if __name__ == "__main__":
    main()
