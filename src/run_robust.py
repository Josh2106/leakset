"""Paper 2: robustness of conformal leak search zones under deployment shift.

Uses the saved models (no retraining). Calibration always happens on the *cal* split,
testing on the *test* split. For every shift we report two regimes:
    orig  : q_hat calibrated under nominal conditions (sigma=0.1 m, all sensors, jitter 5%)
    recal : q_hat re-calibrated on cal data that has the same shift as the test data
            (what a utility would do after detecting a sensor fault / new noise level)

Shifts:
    noise   : test (and recal) measurement noise sigma in {0.05, 0.1, 0.2, 0.3} m
    fail    : 1 failed sensor (every sensor in turn) and 2 failed sensors (10 random pairs);
              a failed sensor reports zero residual
    jitter  : scenarios simulated with +-15% nodal demand uncertainty (trained on +-5%)

Usage:
    python src/run_robust.py --network hanoi --k 7 --seeds 0,1,2,3,4 --models mlp,sage
"""
import argparse
import itertools
import json

import numpy as np
import onnxruntime as ort
import torch

from common import Net, load_data, point_metrics, split_indices
from conformal import calibrate_and_predict, score_fn, set_metrics
from run_edge import make_model, run_batched, session, softmax
from run_main import build

ALPHA = 0.1


def kill(part, sensors, dead, k):
    G, fl, y = part
    G, fl = G.copy(), fl.copy()
    G[:, [sensors[d] for d in dead], 0] = 0
    G[:, :, [6 + d for d in dead]] = 0
    fl[:, list(dead)] = 0
    return G, fl, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--models", default="mlp,sage")
    ap.add_argument("--precision", default="fp32", help="fp32 (PyTorch) | int8s | int8d (ONNX files from run_edge)")
    ap.add_argument("--out", default="results/robust.jsonl")
    a = ap.parse_args()

    net = Net(a.network)
    D = load_data(a.network, jitter=0.05)
    DJ = load_data(a.network, jitter=0.15)

    for seed in map(int, a.seeds.split(",")):
        sp = split_indices(len(D["y"]), seed)
        spj = split_indices(len(DJ["y"]), seed)
        for name in a.models.split(","):
            ck = torch.load(f"results/models/{a.network}_k{a.k}_s{seed}_{name}.pt", weights_only=False)
            sensors, scale, noise = list(ck["sensors"]), ck["scale"], ck["noise"]
            model, sel = make_model(name, net, a.k)
            model.load_state_dict(ck["state"])
            model.eval()
            if a.precision == "fp32":
                def prob(X):
                    with torch.no_grad():
                        return torch.softmax(torch.cat([model(torch.tensor(X[i:i + 1024]))
                                                        for i in range(0, len(X), 1024)]), -1).numpy().astype(np.float64)
            else:
                sess = session(f"results/onnx/{a.network}_k{a.k}_s{seed}_{name}_{a.precision}.onnx", 4)

                def prob(X):
                    return softmax(run_batched(sess, X))

            def feats(data, split, sigma, tag):
                return build(net, data, split, sensors, sigma, scale, np.random.default_rng(tag))

            base = {"network": a.network, "k": a.k, "seed": seed, "model": name, "precision": a.precision}
            cal0 = feats(D, sp["cal"], noise, 1000 + seed)
            Pc0 = prob(cal0[sel])

            def evaluate(shift, level, test, cal_shift):
                Pt, Pc = prob(test[sel]), prob(cal_shift[sel])
                rec = {**base, "shift": shift, "level": level, **point_metrics(Pt, test[2], net)}
                for method in ("lac", "aps"):
                    St = score_fn(method, Pt, np.random.default_rng(seed + 1))
                    for regime, (P_cal, y_cal) in (("orig", (Pc0, cal0[2])), ("recal", (Pc, cal_shift[2]))):
                        Sc = score_fn(method, P_cal, np.random.default_rng(seed))
                        sets, q = calibrate_and_predict(Sc, y_cal, St, ALPHA)
                        m = set_metrics(sets, test[2], net)
                        for kk in ("coverage", "size", "length_m"):
                            rec[f"{method}_{regime}_{kk}"] = m[kk]
                return rec

            recs = []
            # 1) noise level
            for sig in (0.05, 0.1, 0.2, 0.3):
                test = feats(D, sp["test"], sig, 5000 + seed)
                cal_s = feats(D, sp["cal"], sig, 6000 + seed)
                recs.append(evaluate("noise", sig, test, cal_s))
            # 2) sensor failures
            test0 = feats(D, sp["test"], noise, 5000 + seed)
            cal_f0 = feats(D, sp["cal"], noise, 6000 + seed)
            rng = np.random.default_rng(42 + seed)
            pairs = list(itertools.combinations(range(a.k), 2))
            choice = [pairs[i] for i in rng.choice(len(pairs), min(10, len(pairs)), replace=False)]
            for nf, combos in ((1, [(d,) for d in range(a.k)]), (2, choice)):
                rows = [evaluate("fail", nf, kill(test0, sensors, c, a.k), kill(cal_f0, sensors, c, a.k)) for c in combos]
                agg = {kk: (float(np.mean([r[kk] for r in rows])) if isinstance(rows[0][kk], float) else rows[0][kk])
                       for kk in rows[0]}
                agg["worst_lac_orig_coverage"] = float(min(r["lac_orig_coverage"] for r in rows))
                agg["n_combos"] = len(rows)
                recs.append(agg)
            # 3) demand-uncertainty shift (different simulated dataset)
            testj = feats(DJ, spj["test"], noise, 5000 + seed)
            calj = feats(DJ, spj["cal"], noise, 6000 + seed)
            recs.append(evaluate("jitter", 0.15, testj, calj))

            with open(a.out, "a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            for r in recs:
                print(f"{a.network} k={a.k} s={seed} {name:4s} {a.precision} {r['shift']:6s} {r['level']:<5} "
                      f"top1 {r['top1']:.3f} | LAC cov orig {r['lac_orig_coverage']:.3f} recal {r['lac_recal_coverage']:.3f} "
                      f"| size orig {r['lac_orig_size']:.1f} recal {r['lac_recal_size']:.1f}", flush=True)


if __name__ == "__main__":
    main()
