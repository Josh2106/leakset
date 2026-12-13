"""Leak-size-conditional (Mondrian) conformal search zones.

Marginal split-conformal guarantees 1-alpha coverage *on average*; small leaks, whose
pressure signature is weakest, are under-covered. A district-metered area records the
inflow at its inlet, so the leak flow (inflow increase over the expected demand) is
observable approximately. We bin scenarios into terciles of the *estimated* leak flow
(bin edges from the calibration set) and calibrate a separate threshold in each bin
(Mondrian conformal, Vovk et al.), which guarantees 1-alpha coverage within each bin.

The flow estimate is modelled as leak_frac * LogNormal(0, err) with err in {0, 0.2, 0.4}
(exact, ~20% and ~40% metering error). Coverage per bin is reported on the TRUE leak-size
terciles, so measurement error is honestly reflected.

Usage:  python src/eval_mondrian.py
"""
import json

import numpy as np

from common import Net, load_data, split_indices
from conformal import _qhat, lac_all, set_metrics

ALPHA = 0.1
SETTINGS = (("hanoi", 4), ("hanoi", 7), ("net3", 6), ("net3", 11))


def main():
    out = open("results/mondrian.jsonl", "w")
    for net_name, k in SETTINGS:
        net = Net(net_name)
        D = load_data(net_name, jitter=0.05)
        for model in ("mlp", "sage"):
            for s in range(5):
                f = np.load(f"results/probs/main_{net_name}_k{k}_s{s}_n0.1_f0_j0.05_{model}.npz")
                sp = split_indices(len(D["y"]), s)
                yc, yt = f["y_cal"], f["y_test"]
                assert (D["y"][sp["test"]] == yt).all() and (D["y"][sp["cal"]] == yc).all()
                Sc, St = lac_all(f["P_cal"]), lac_all(f["P_test"])
                sc = Sc[np.arange(len(yc)), yc]
                lc_true, lt_true = D["leak_frac"][sp["cal"]], D["leak_frac"][sp["test"]]
                true_bin = np.digitize(lt_true, np.quantile(lc_true, [1 / 3, 2 / 3]))
                variants = {"marginal": St <= _qhat(sc, ALPHA)}
                for err in (0.0, 0.2, 0.4):
                    rr = np.random.default_rng(99 + s)
                    lc = lc_true * rr.lognormal(0, err, len(yc))
                    lt = lt_true * rr.lognormal(0, err, len(yt))
                    edges = np.quantile(lc, [1 / 3, 2 / 3])
                    bc, bt = np.digitize(lc, edges), np.digitize(lt, edges)
                    sets = np.zeros_like(St, dtype=bool)
                    for b in range(3):
                        sets[bt == b] = St[bt == b] <= _qhat(sc[bc == b], ALPHA)
                    variants[f"mondrian_e{err}"] = sets
                for name, sets in variants.items():
                    m = set_metrics(sets, yt, net)
                    cov = sets[np.arange(len(yt)), yt]
                    size = sets.sum(1)
                    rec = {"network": net_name, "k": k, "model": model, "seed": s, "variant": name,
                           **m, **{f"cov_bin{b}": float(cov[true_bin == b].mean()) for b in range(3)},
                           **{f"size_bin{b}": float(size[true_bin == b].mean()) for b in range(3)}}
                    out.write(json.dumps(rec) + "\n")
        print("done", net_name, k, flush=True)
    out.close()


if __name__ == "__main__":
    main()
