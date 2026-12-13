"""Paper 2: edge deployment of trained leak localizers (ONNX FP32 -> static INT8).

For each saved model (results/models/{net}_k{k}_s{seed}_{name}.pt) this script
  1. rebuilds exactly the same val/cal/test features used in training (same sensors,
     same noise RNG), plus a calibration batch for quantization from the TRAIN split;
  2. exports FP32 ONNX and checks it against PyTorch;
  3. statically quantizes to INT8 (QDQ, signed activations & weights, per-channel);
  4. measures file size, single-sample latency (1 and 4 threads; median / p95) and
     resident-memory increase of an inference session;
  5. measures point accuracy and conformal coverage/size in three regimes:
       fp32        : calibrate on FP32 probs, test on FP32 probs (reference)
       int8_naive  : FP32 threshold q_hat reused on INT8 test probs (deploy w/o recalib.)
       int8_recal  : calibrate on INT8 probs, test on INT8 probs (recalibrated on device)

Usage:
    python src/run_edge.py --network hanoi --k 7 --seeds 0,1,2,3,4 --models mlp,gcn,sage
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import onnxruntime as ort
import psutil
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_dynamic, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from common import Net, load_data, point_metrics, split_indices
from conformal import calibrate_and_predict, score_fn, set_metrics
from models import GCN, MLP, LeakSAGE
from run_main import build

ALPHA = 0.1


class Reader(CalibrationDataReader):
    def __init__(self, X, name, bs=32):
        self.batches = [X[i:i + bs] for i in range(0, len(X), bs)]
        self.name, self.i = name, 0

    def get_next(self):
        if self.i >= len(self.batches):
            return None
        self.i += 1
        return {self.name: self.batches[self.i - 1]}


def make_model(name, net, k):
    if name == "mlp":
        return MLP(k + 2, net.nj), 1
    if name == "gcn":
        return GCN(net.norm_adj(weighted=False), net.nj, 6 + k), 0
    if name == "sage":
        return LeakSAGE(net.norm_adj(weighted=True), net.n, net.nj, 6 + k), 0
    raise ValueError(name)


def session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True)).astype(np.float64)


def run_batched(sess, X, bs=1024):
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {name: X[i:i + bs]})[0] for i in range(0, len(X), bs)])


def latency(path, x1, threads, n=1000, warm=100):
    s = session(path, threads)
    name = s.get_inputs()[0].name
    for _ in range(warm):
        s.run(None, {name: x1})
    t = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter_ns()
        s.run(None, {name: x1})
        t[i] = (time.perf_counter_ns() - t0) / 1e3
    return float(np.median(t)), float(np.percentile(t, 95))


def ram_mb(path, x1):
    """Resident-memory increase (MB) from creating a 1-thread session and running it."""
    gc.collect()
    proc = psutil.Process()
    r0 = proc.memory_info().rss
    s = session(path, 1)
    s.run(None, {s.get_inputs()[0].name: x1})
    r1 = proc.memory_info().rss
    del s
    gc.collect()
    return (r1 - r0) / 2**20


def conformal_block(P_cal, y_cal, P_test, y_test, net, method, seed):
    S_cal = score_fn(method, P_cal, np.random.default_rng(seed))
    S_test = score_fn(method, P_test, np.random.default_rng(seed + 1))
    sets, q = calibrate_and_predict(S_cal, y_cal, S_test, ALPHA)
    return set_metrics(sets, y_test, net), q, S_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--models", default="mlp,gcn,sage")
    ap.add_argument("--ncalib", type=int, default=1000, help="train samples for INT8 calibration")
    ap.add_argument("--out", default="results/edge.jsonl")
    a = ap.parse_args()

    os.makedirs("results/onnx", exist_ok=True)
    net = Net(a.network)
    D = load_data(a.network, jitter=0.05)

    for seed in map(int, a.seeds.split(",")):
        sp = split_indices(len(D["y"]), seed)
        for name in a.models.split(","):
            ck = torch.load(f"results/models/{a.network}_k{a.k}_s{seed}_{name}.pt", weights_only=False)
            sensors, scale, noise = list(ck["sensors"]), ck["scale"], ck["noise"]
            model, sel = make_model(name, net, a.k)
            model.load_state_dict(ck["state"])
            model.eval()

            rng_fixed = np.random.default_rng(1000 + seed)
            parts = {s: build(net, D, sp[s], sensors, noise, scale, rng_fixed) for s in ("val", "cal", "test")}
            Xc, yc = parts["cal"][sel], parts["cal"][2]
            Xt, yt = parts["test"][sel], parts["test"][2]
            calib_idx = sp["train"][: a.ncalib]
            Xq = build(net, D, calib_idx, sensors, noise, scale, np.random.default_rng(777 + seed))[sel]

            stem = f"results/onnx/{a.network}_k{a.k}_s{seed}_{name}"
            paths = {"fp32": stem + "_fp32.onnx", "int8s": stem + "_int8s.onnx", "int8d": stem + "_int8d.onnx"}
            pre = stem + "_pre.onnx"
            torch.onnx.export(model, (torch.tensor(Xt[:1]),), paths["fp32"], input_names=["x"],
                              output_names=["logits"], dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
                              opset_version=17, dynamo=False)
            quant_pre_process(paths["fp32"], pre, skip_symbolic_shape=True)
            # static: INT8 weights (per-channel) + INT8 activations calibrated on train data,
            # restricted to the MatMul/Gemm layers that hold ~all FLOPs and parameters
            quantize_static(pre, paths["int8s"], Reader(Xq, "x"), quant_format=QuantFormat.QDQ,
                            activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                            per_channel=True, op_types_to_quantize=["MatMul", "Gemm"])
            # dynamic: INT8 weights, activation ranges computed on the fly (no calibration data)
            quantize_dynamic(pre, paths["int8d"], weight_type=QuantType.QInt8,
                             op_types_to_quantize=["MatMul", "Gemm"])
            os.remove(pre)

            with torch.no_grad():
                Lt_torch = torch.cat([model(torch.tensor(Xt[i:i + 1024])) for i in range(0, len(Xt), 1024)]).numpy()
            P = {}
            for prec, path in paths.items():
                s_ = session(path, 4)
                P[prec] = (softmax(run_batched(s_, Xc)), softmax(run_batched(s_, Xt)))
                if prec == "fp32":
                    diff = float(np.abs(Lt_torch - run_batched(s_, Xt)).max())
                del s_

            rec = {"network": a.network, "k": a.k, "seed": seed, "model": name,
                   "params": sum(p.numel() for p in model.parameters()),
                   "max_abs_diff_torch_onnx": diff}
            x1 = Xt[:1].copy()
            for prec, path in paths.items():
                rec[f"{prec}_size_kb"] = os.path.getsize(path) / 1024
                for kk, v in point_metrics(P[prec][1], yt, net).items():
                    rec[f"{prec}_{kk}"] = v
                for th in (1, 4):
                    med, p95 = latency(path, x1, th)
                    rec[f"{prec}_lat_med_us_t{th}"], rec[f"{prec}_lat_p95_us_t{th}"] = med, p95
                rec[f"{prec}_ram_mb"] = ram_mb(path, x1)
                if prec != "fp32":
                    rec[f"{prec}_top1_agree"] = float((P["fp32"][1].argmax(1) == P[prec][1].argmax(1)).mean())
                    rec[f"{prec}_mean_tv"] = float(0.5 * np.abs(P["fp32"][1] - P[prec][1]).sum(1).mean())

            for method in ("lac", "aps"):
                m32, q32, _ = conformal_block(P["fp32"][0], yc, P["fp32"][1], yt, net, method, seed)
                res = {"fp32": m32}
                rec[f"{method}_qhat_fp32"] = q32
                for prec in ("int8s", "int8d"):
                    mr, q8, S8 = conformal_block(P[prec][0], yc, P[prec][1], yt, net, method, seed)
                    res[f"{prec}_naive"] = set_metrics(S8 <= q32, yt, net)
                    res[f"{prec}_recal"] = mr
                    rec[f"{method}_qhat_{prec}"] = q8
                for tag, m in res.items():
                    for kk in ("coverage", "size", "length_m"):
                        rec[f"{method}_{tag}_{kk}"] = m[kk]

            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{a.network} k={a.k} s={seed} {name:4s} | KB " +
                  "/".join(f"{rec[p+'_size_kb']:.0f}" for p in paths) +
                  " | top1 " + "/".join(f"{rec[p+'_top1']:.3f}" for p in paths) +
                  " | lat1us " + "/".join(f"{rec[p+'_lat_med_us_t1']:.0f}" for p in paths) +
                  f" | LAC cov {rec['lac_fp32_coverage']:.3f} s-naive {rec['lac_int8s_naive_coverage']:.3f}"
                  f" s-recal {rec['lac_int8s_recal_coverage']:.3f} d-naive {rec['lac_int8d_naive_coverage']:.3f}"
                  f" | diff {diff:.1e}", flush=True)


if __name__ == "__main__":
    main()
