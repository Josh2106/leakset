"""LeakSet scenario generator.

Simulates single-leak scenarios with WNTR (pressure-driven demand) and stores the
noise-free pressure residual (nominal - leak) at every junction. Sensor subsets
and measurement noise are applied later, at training time, so one dataset can be
reused for every sensor-count and noise ablation.

Usage:
    python src/simulate.py --network hanoi --n 20000 --seed 1
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
import wntr

warnings.filterwarnings("ignore")

NETWORKS = {
    # Hanoi topology with the commercial-diameter design distributed with LeakG3PD
    # (Pilotto Figueiredo et al., IDEAL 2024). Single steady-state snapshot.
    "hanoi": {"inp": "networks/Hanoi_LeakG3PD.inp", "hours": [0]},
    # EPANET Net3 as bundled with WNTR. Extended-period run; one snapshot per hour.
    "net3": {"inp": "Net3", "hours": list(range(1, 24))},
}

AREA_MIN, AREA_MAX = 5e-4, 5e-3      # leak orifice area range (m^2), log-uniform
DEMAND_JITTER = 0.05                 # default per-junction demand multiplier ~ U(1-j, 1+j)
REQ_P, MIN_P = 20.0, 0.0             # PDD required / minimum pressure (m)


def load(net, duration_s):
    wn = wntr.network.WaterNetworkModel(NETWORKS[net]["inp"])
    wn.options.time.duration = duration_s
    wn.options.time.hydraulic_timestep = 3600
    wn.options.time.report_timestep = 3600
    wn.options.hydraulic.demand_model = "PDD"
    wn.options.hydraulic.required_pressure = REQ_P
    wn.options.hydraulic.minimum_pressure = MIN_P
    return wn


def nominal(net):
    """Pressure at every junction for every hour of the nominal (no-leak, no-jitter) model."""
    hours = NETWORKS[net]["hours"]
    wn = load(net, max(hours) * 3600)
    res = wntr.sim.WNTRSimulator(wn).run_sim()
    p = res.node["pressure"][wn.junction_name_list]
    return {h: p.loc[h * 3600].to_numpy(np.float64) for h in hours}


_NOM = None
_NET = None
_JIT = DEMAND_JITTER


def _init(net, jitter):
    # Runs in each worker process (Windows uses spawn, so module globals must be set here).
    global _NOM, _NET, _JIT
    _NET = net
    _JIT = jitter
    _NOM = nominal(net)


def one(args):
    """Simulate one leak scenario; return (residual vector, metadata) or None on failure."""
    idx, seed = args
    rng = np.random.default_rng(seed)
    hours = NETWORKS[_NET]["hours"]
    h = int(rng.choice(hours))
    wn = load(_NET, h * 3600)
    juncs = wn.junction_name_list
    for j in juncs:
        ts = wn.get_node(j).demand_timeseries_list
        if len(ts):
            ts[0].base_value *= rng.uniform(1 - _JIT, 1 + _JIT)
    li = int(rng.integers(len(juncs)))
    area = float(np.exp(rng.uniform(np.log(AREA_MIN), np.log(AREA_MAX))))
    wn.get_node(juncs[li]).add_leak(wn, area=area, start_time=0)
    try:
        res = wntr.sim.WNTRSimulator(wn).run_sim()
    except Exception:
        return None
    p = res.node["pressure"][juncs].loc[h * 3600].to_numpy(np.float64)
    if not np.all(np.isfinite(p)):
        return None
    dem = res.node["demand"][juncs].loc[h * 3600].clip(lower=0).sum()
    q = float(res.node["leak_demand"][juncs[li]].loc[h * 3600])
    return idx, (_NOM[h] - p).astype(np.float32), li, area, h, q / max(dem, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", choices=list(NETWORKS), required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="data")
    ap.add_argument("--jitter", type=float, default=0.05, help="per-junction demand multiplier half-width")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    seeds = np.random.SeedSequence(a.seed).generate_state(a.n)
    t0 = time.perf_counter()
    with Pool(a.workers, initializer=_init, initargs=(a.network, a.jitter)) as pool:
        rows = [r for r in pool.imap_unordered(one, list(zip(range(a.n), seeds)), chunksize=16) if r]
    rows.sort(key=lambda r: r[0])
    elapsed = time.perf_counter() - t0

    X = np.stack([r[1] for r in rows])
    y = np.array([r[2] for r in rows], np.int64)
    meta = np.array([[r[3], r[4], r[5]] for r in rows], np.float64)  # area, hour, leak fraction
    stem = f"{a.network}_s{a.seed}_j{a.jitter}"
    path = os.path.join(a.out, stem + ".npz")
    np.savez_compressed(path, X=X, y=y, area=meta[:, 0], hour=meta[:, 1], leak_frac=meta[:, 2])

    info = {
        "network": a.network, "requested": a.n, "ok": len(rows), "failed": a.n - len(rows),
        "seconds": round(elapsed, 1), "junctions": int(X.shape[1]),
        "leak_frac_pct": [round(100 * float(np.percentile(meta[:, 2], q)), 2) for q in (5, 50, 95)],
        "max_residual_m": [round(float(np.percentile(X.max(1), q)), 3) for q in (5, 50, 95)],
        "area_range": [AREA_MIN, AREA_MAX], "demand_jitter": a.jitter,
        "pdd": [REQ_P, MIN_P], "wntr": wntr.__version__,
    }
    with open(os.path.join(a.out, stem + ".json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
