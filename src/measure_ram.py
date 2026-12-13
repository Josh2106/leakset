"""Paper 2: deployment memory footprint of each ONNX model, measured in a fresh process.

For every model file we start a new Python process that imports numpy + onnxruntime,
records its resident set size (RSS), creates a single-thread inference session, runs
200 single-sample inferences and records RSS and the peak working set again.
Measuring in a fresh process avoids allocator reuse that makes in-process deltas
meaningless at this (sub-MB) scale.

Usage:  python src/measure_ram.py      -> results/ram.jsonl
"""
import glob
import json
import os
import re
import subprocess
import sys

CHILD = r"""
import sys, json, numpy as np, psutil, onnxruntime as ort
p = psutil.Process(); r0 = p.memory_info().rss
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
s = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"])
i = s.get_inputs()[0]
shape = [1 if not isinstance(d, int) else d for d in i.shape]
x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
r1 = p.memory_info().rss
for _ in range(200):
    s.run(None, {i.name: x})
m = p.memory_info()
print(json.dumps({"rss_base_mb": r0 / 2**20, "rss_loaded_mb": r1 / 2**20, "rss_after_mb": m.rss / 2**20,
                  "peak_mb": getattr(m, "peak_wset", m.rss) / 2**20}))
"""


def main():
    out = open("results/ram.jsonl", "w")
    pat = re.compile(r"(hanoi|net3)_k(\d+)_s0_(mlp|gcn|sage)_(fp32|int8s|int8d)\.onnx$")
    for path in sorted(glob.glob("results/onnx/*_s0_*.onnx")):
        m = pat.search(os.path.basename(path))
        if not m:
            continue
        vals = []
        for _ in range(3):  # three fresh processes; report the median
            r = subprocess.run([sys.executable, "-c", CHILD, path], capture_output=True, text=True, check=True)
            vals.append(json.loads(r.stdout.strip().splitlines()[-1]))
        med = {k: sorted(v[k] for v in vals)[1] for k in vals[0]}
        rec = {"network": m[1], "k": int(m[2]), "model": m[3], "precision": m[4], **med,
               "session_mb": med["rss_after_mb"] - med["rss_base_mb"]}
        out.write(json.dumps(rec) + "\n")
        print(f"{m[1]} k={m[2]} {m[3]:4s} {m[4]:5s} base {med['rss_base_mb']:.1f} MB  +session {rec['session_mb']:.2f} MB  peak {med['peak_mb']:.1f} MB", flush=True)
    out.close()


if __name__ == "__main__":
    main()
