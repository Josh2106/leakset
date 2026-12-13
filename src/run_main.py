"""Train and evaluate all localization models for one (network, #sensors, seed, noise).

Saves predicted probabilities on val/cal/test (used later by the conformal step)
and appends point metrics to results/main.jsonl.

Usage:
    python src/run_main.py --network hanoi --k 4 --seed 0 --noise 0.1
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier

from common import Net, load_data, place_sensors, point_metrics, split_indices
from models import GCN, MLP, LeakSAGE, sensitivity_scores, sensitivity_signatures

torch.set_num_threads(int(os.environ.get("LS_THREADS", "8")))


def build(net, D, idx, sensors, noise, scale, rng):
    """Return graph features (B,N,F), flat sensor features (B,k+2), labels."""
    X = D["X"][idx].astype(np.float64)
    hours = D["hour"][idx].astype(int)
    R = X[:, sensors] + (rng.normal(0, noise, (len(idx), len(sensors))) if noise > 0 else 0)
    R = R / scale
    hs, hc = np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24)
    if net.name == "hanoi":
        hs, hc = np.zeros_like(hs), np.zeros_like(hc)
    flat = np.concatenate([R, hs[:, None], hc[:, None]], 1)

    # Node features: [local residual, is_sensor, nominal pressure, elevation, sin h, cos h,
    #                 global sensor-residual vector (k values, broadcast to every node)].
    # The broadcast global context lets nodes far (in hops) from every sensor still see
    # all measurements; message passing then adds the hydraulic-topology prior.
    B, N, k = len(idx), net.n, len(sensors)
    G = np.zeros((B, N, 6 + k), np.float32)
    G[:, sensors, 0] = R
    G[:, sensors, 1] = 1.0
    nom = np.stack([net.nom[h] for h in hours])          # (B, NJ)
    G[:, : net.nj, 2] = (nom - 50.0) / 25.0
    G[:, :, 3] = net.elev[None, :]
    G[:, :, 4] = hs[:, None]
    G[:, :, 5] = hc[:, None]
    G[:, :, 6:] = R[:, None, :]
    return G, flat.astype(np.float32), D["y"][idx]


def train_torch(model, Xtr_fn, ytr, Xva, yva, epochs, lr=3e-3, bs=256, seed=0):
    """Train with fresh measurement noise each epoch (Xtr_fn(epoch) -> features)."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xva_t, yva_t = torch.tensor(Xva), torch.tensor(yva)
    ytr_t = torch.tensor(ytr)
    best, best_state, g = np.inf, None, torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        Xtr_t = torch.tensor(Xtr_fn(ep))
        model.train()
        perm = torch.randperm(len(ytr_t), generator=g)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(model(Xtr_t[b]), ytr_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = F.cross_entropy(model(Xva_t), yva_t).item()
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def predict(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X)), -1).numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--models", default="sens,rf,mlp,gcn,sage")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--fail_sensor", type=int, default=0, help="zero out this many sensors at test time")
    ap.add_argument("--jitter", type=float, default=0.05, help="which dataset (demand jitter) to use")
    a = ap.parse_args()

    os.makedirs("results/probs", exist_ok=True)
    os.makedirs("results/models", exist_ok=True)
    net = Net(a.network)
    D = load_data(a.network, jitter=a.jitter)
    sp = split_indices(len(D["y"]), a.seed)
    sensors, cov = place_sensors(D["X"][sp["train"]], D["y"][sp["train"]], net.nj, a.k, a.noise)
    scale = float(np.percentile(D["X"][sp["train"]][:, sensors], 95)) + 1e-9

    rng_fixed = np.random.default_rng(1000 + a.seed)
    parts = {s: build(net, D, sp[s], sensors, a.noise, scale, rng_fixed) for s in ("val", "cal", "test")}
    if a.fail_sensor > 0:  # robustness: a failed sensor reports zero residual at test time
        G, fl, y = parts["test"]
        dead = list(range(a.fail_sensor))
        G = G.copy(); fl = fl.copy()
        G[:, [sensors[d] for d in dead], 0] = 0
        G[:, :, [6 + d for d in dead]] = 0
        fl[:, dead] = 0
        parts["test"] = (G, fl, y)

    def tr_feats(ep):
        return build(net, D, sp["train"], sensors, a.noise, scale, np.random.default_rng(a.seed * 10007 + ep))

    ytr = D["y"][sp["train"]]
    common = {"network": a.network, "k": a.k, "seed": a.seed, "noise": a.noise, "tag": a.tag,
              "sensors": [net.junctions[s] for s in sensors], "sensor_cover": cov,
              "fail_sensor": a.fail_sensor, "jitter": a.jitter}
    out = {}
    for name in a.models.split(","):
        t0 = time.perf_counter()
        params = None
        if name == "sens":
            Gtr, fltr, _ = tr_feats(0)
            sig = sensitivity_signatures(fltr[:, : a.k], ytr, net.nj)
            temps = [0.01, 0.02, 0.05, 0.1, 0.2]
            nll = [-np.log(sensitivity_scores(parts["val"][1][:, : a.k], sig, t)[np.arange(len(parts["val"][2])), parts["val"][2]] + 1e-12).mean() for t in temps]
            T = temps[int(np.argmin(nll))]
            P = {s: sensitivity_scores(parts[s][1][:, : a.k], sig, T) for s in parts}
        elif name == "rf":
            _, fltr, _ = tr_feats(0)
            rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=8, random_state=a.seed)
            rf.fit(fltr, ytr)
            P = {}
            for s in parts:
                p = np.zeros((len(parts[s][2]), net.nj))
                p[:, rf.classes_] = rf.predict_proba(parts[s][1])
                P[s] = p
        else:
            if name == "mlp":
                model = MLP(a.k + 2, net.nj)
                fx, sel = (lambda ep: tr_feats(ep)[1]), 1
            elif name == "gcn":
                model = GCN(net.norm_adj(weighted=False), net.nj, 6 + a.k)
                fx, sel = (lambda ep: tr_feats(ep)[0]), 0
            elif name == "sage":
                model = LeakSAGE(net.norm_adj(weighted=True), net.n, net.nj, 6 + a.k)
                fx, sel = (lambda ep: tr_feats(ep)[0]), 0
            else:
                raise ValueError(name)
            params = sum(p.numel() for p in model.parameters())
            model, _ = train_torch(model, fx, ytr, parts["val"][sel], parts["val"][2], a.epochs, seed=a.seed)
            P = {s: predict(model, parts[s][sel]) for s in parts}
            if a.tag == "main" and a.fail_sensor == 0 and a.jitter == 0.05:
                torch.save({"state": model.state_dict(), "name": name, "k": a.k, "sensors": sensors,
                            "scale": scale, "noise": a.noise},
                           f"results/models/{a.network}_k{a.k}_s{a.seed}_{name}.pt")
        secs = time.perf_counter() - t0
        m = point_metrics(P["test"], parts["test"][2], net)
        rec = {**common, "model": name, "train_s": round(secs, 1), "params": params, **m}
        out[name] = rec
        np.savez_compressed(f"results/probs/{a.tag}_{a.network}_k{a.k}_s{a.seed}_n{a.noise}_f{a.fail_sensor}_j{a.jitter}_{name}.npz",
                            P_val=P["val"], P_cal=P["cal"], P_test=P["test"],
                            y_val=parts["val"][2], y_cal=parts["cal"][2], y_test=parts["test"][2])
        with open("results/main.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{a.network} k={a.k} seed={a.seed} {name:5s} top1={m['top1']:.3f} top5={m['top5']:.3f} "
              f"ATD={m['atd_hops']:.2f} hops / {m['atd_m']:.0f} m  ({secs:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
