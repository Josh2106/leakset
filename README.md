# LeakSet

Code and result logs for two papers on leak localization in water distribution networks:

1. **Guaranteed-Coverage Leak Search Zones in Water Distribution Networks Using Conformal Graph Neural Networks** (submitted to IATMSI 2027)
2. **Does Uncertainty Survive Compression? INT8 Edge Deployment of Conformal Graph Neural Network Leak Localizers** (submitted to ICETICS 2027)

A graph neural network (LeakSAGE) reads a few pressure sensors and outputs a probability for each junction. Split-conformal prediction turns that into a **search zone**: a set of junctions that contains the true leak with a chosen probability (e.g. 90%). The second paper checks whether that guarantee still holds after INT8 quantization for edge devices, and under sensor noise, sensor failure and demand shift.

## Setup

Tested with Python 3.12 on Windows (CPU only).

```bash
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Networks: Hanoi (`networks/Hanoi_LeakG3PD.inp`, from the LeakG3PD benchmark) and Net3 (bundled with WNTR).

## Reproducing the results

Run everything from the repository root.

```bash
# 1. Simulate 20,000 leak scenarios per network (WNTR, pressure-driven demand)
python src/simulate.py --network hanoi
python src/simulate.py --network net3
python src/simulate.py --network hanoi --jitter 0.15   # demand-shift study (Paper 2)
python src/simulate.py --network net3  --jitter 0.15

# 2. Train all models (5 seeds) and the sensor-budget sweep
python src/batch.py --plan p1_main
python src/batch.py --plan p1_sweep

# 3. Conformal evaluation (Paper 1)
python src/eval_conformal.py --tag main
python src/eval_conformal.py --tag sweep
python src/eval_mondrian.py

# 4. Edge deployment and robustness (Paper 2)
python src/run_edge.py --network hanoi --k 7
python src/run_edge.py --network net3  --k 11
python src/run_robust.py --network hanoi --k 7
python src/run_robust.py --network net3  --k 11
python src/run_robust.py --network hanoi --k 7  --precision int8d
python src/run_robust.py --network net3  --k 11 --precision int8d
python src/measure_ram.py
python src/measure_recal.py

# 5. Tables, figures and summaries
python src/make_report.py
python src/make_report2.py
```

## Repository layout

| Path | Contents |
|---|---|
| `src/simulate.py` | WNTR leak-scenario generator |
| `src/common.py`, `src/models.py` | Data loading, sensor placement, baselines (sensitivity, RF, MLP, GCN) and LeakSAGE |
| `src/conformal.py` | LAC / APS / RAPS scores and graph diffusion |
| `src/run_main.py`, `src/batch.py` | Training and evaluation runs |
| `src/eval_conformal.py`, `src/eval_mondrian.py` | Conformal search-zone evaluation, including leak-flow-conditional (Mondrian) conformal |
| `src/run_edge.py`, `src/run_robust.py`, `src/measure_*.py` | ONNX/INT8 export, latency, memory, recalibration, robustness |
| `src/make_report*.py` | Tables and figures |
| `results/*.jsonl`, `results/summary_p*.md` | Raw result logs and summaries behind every number in the papers |

Simulated datasets, trained models and ONNX files are not stored here; steps 1–4 regenerate them.

## License

MIT
