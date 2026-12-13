"""Build every table and figure of Paper 2 directly from results/{edge,robust,ram}.jsonl.

Outputs: paper2/tables/*.tex, paper2/figs/*.pdf and results/summary_p2.md.
No number in the paper is typed by hand.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_T, OUT_F = "paper2/tables", "paper2/figs"
NAMES = {"mlp": "MLP", "gcn": "GCN", "sage": "LeakSAGE"}
NETNAME = {"hanoi": "Hanoi", "net3": "Net3"}
SETTINGS = [("hanoi", 4), ("hanoi", 7), ("net3", 6), ("net3", 11)]
PREC = {"fp32": "FP32", "int8s": "INT8-S", "int8d": "INT8-D"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def jl(path):
    with open(path) as f:
        return pd.DataFrame([json.loads(x) for x in f if x.strip()])


def wrap(tex_rows, header, colspec, caption, label):
    return ("\\begin{table}[t]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label + "}\n"
            "\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{" + colspec + "}\n\\toprule\n"
            + header + "\n\\midrule\n" + "\n".join(tex_rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def table_cost(E, RAM, md):
    """Size, accuracy, latency, memory per model and precision (Net3 k=11, Hanoi k=7)."""
    rows = []
    for net, k in [("hanoi", 7), ("net3", 11)]:
        sub = E[(E.network == net) & (E.k == k)]
        for i, m in enumerate(["mlp", "gcn", "sage"]):
            s = sub[sub.model == m]
            ram = RAM[(RAM.network == net) & (RAM.k == k) & (RAM.model == m)].set_index("precision").session_mb
            for j, p in enumerate(PREC):
                lead = (f"\\multirow{{9}}{{*}}{{\\rotatebox{{90}}{{{NETNAME[net]}, $k$={k}}}}}" if i == 0 and j == 0 else "")
                mod = f"\\multirow{{3}}{{*}}{{{NAMES[m]}}}" if j == 0 else ""
                agree = "--" if p == "fp32" else f"{100*s[f'{p}_top1_agree'].mean():.0f}"
                rows.append(f"{lead} & {mod} & {PREC[p]} & {s[f'{p}_size_kb'].mean():.0f} & {100*s[f'{p}_top1'].mean():.1f} & "
                            f"{agree} & {s[f'{p}_lat_med_us_t1'].mean():.0f} & {s[f'{p}_lat_p95_us_t1'].mean():.0f} & "
                            f"{s[f'{p}_lat_med_us_t4'].mean():.0f} & {ram[p]:.1f} \\\\")
                md.append(f"| {net} k={k} | {m} | {p} | {s[f'{p}_size_kb'].mean():.0f} KB | top1 {100*s[f'{p}_top1'].mean():.1f} | "
                          f"agree {agree} | lat1 {s[f'{p}_lat_med_us_t1'].mean():.0f}/{s[f'{p}_lat_p95_us_t1'].mean():.0f} us | "
                          f"lat4 {s[f'{p}_lat_med_us_t4'].mean():.0f} us | session {ram[p]:.1f} MB | params {int(s.params.mean())} |")
            if i < 2:
                rows.append("\\cmidrule(l){2-10}")
        rows.append("\\midrule")
    rows = rows[:-1]
    header = ("& Model & Prec. & Size & Top-1 & Agr. & \\multicolumn{2}{c}{1 thread ($\\mu$s)} & 4 thr. & RAM \\\\\n"
              "\\cmidrule(lr){7-8}\n& & & (KB) & (\\%) & (\\%) & med. & p95 & med. & (MB) \\\\")
    cap = ("Deployment cost on a laptop CPU (ONNX Runtime, single-sample inference, mean over 5 seeds). "
           "INT8-S = static (calibrated activations), INT8-D = dynamic quantization. Agr.\\ = top-1 agreement with FP32. "
           "RAM = resident-memory increase of an inference session (fresh process, seed 0).")
    open(f"{OUT_T}/cost.tex", "w").write(wrap(rows, header, "cllrrrrrrr", cap, "tab:cost"))


def table_quant_cov(E, md):
    """LAC coverage at alpha=0.1 under quantization: naive threshold reuse vs recalibration."""
    rows = []
    for net, k in SETTINGS:
        sub = E[(E.network == net) & (E.k == k)]
        for i, m in enumerate(["mlp", "gcn", "sage"]):
            s = sub[sub.model == m]
            c = lambda t: f"{100*s[f'lac_{t}_coverage'].mean():.1f}"
            w = lambda t: f"{100*s[f'lac_{t}_coverage'].min():.0f}"
            z = lambda t: f"{s[f'lac_{t}_size'].mean():.1f}"
            lead = f"\\multirow{{3}}{{*}}{{{NETNAME[net]}, $k$={k}}}" if i == 0 else ""
            rows.append(f"{lead} & {NAMES[m]} & {c('fp32')} & {z('fp32')} & {c('int8s_naive')} ({w('int8s_naive')}) & "
                        f"{c('int8s_recal')} & {z('int8s_recal')} & {c('int8d_naive')} ({w('int8d_naive')}) & "
                        f"{c('int8d_recal')} & {z('int8d_recal')} \\\\")
            md.append(f"| {net} k={k} | {m} | fp32 {c('fp32')} size {z('fp32')} | S naive {c('int8s_naive')} (worst {w('int8s_naive')}) "
                      f"recal {c('int8s_recal')} size {z('int8s_recal')} | D naive {c('int8d_naive')} (worst {w('int8d_naive')}) "
                      f"recal {c('int8d_recal')} size {z('int8d_recal')} |")
        rows.append("\\midrule")
    rows = rows[:-1]
    header = ("& & \\multicolumn{2}{c}{FP32} & \\multicolumn{3}{c}{INT8-S} & \\multicolumn{3}{c}{INT8-D} \\\\\n"
              "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
              "Setting & Model & Cov. & Size & Reuse & Recal. & Size & Reuse & Recal. & Size \\\\")
    cap = ("Coverage (\\%) of 90\\% LAC search zones after quantization. Reuse = FP32 threshold applied to the INT8 model "
           "(mean, worst seed in brackets); Recal.\\ = threshold recalibrated on the INT8 model's own outputs. Size = mean zone size (junctions).")
    open(f"{OUT_T}/quantcov.tex", "w").write(wrap(rows, header, "llccccccccc"[:10], cap, "tab:quantcov"))


def table_shift(R, md):
    """Sensor failure and demand-uncertainty shift, LeakSAGE (FP32 and INT8-D)."""
    rows = []
    for net, k in SETTINGS:
        lead_done = False
        for shift, level, label in [("fail", 1, "1 sensor failed"), ("fail", 2, "2 sensors failed"), ("jitter", 0.15, "Demand $\\pm$15\\%")]:
            cells = []
            for prec in ["fp32", "int8d"]:
                s = R[(R.network == net) & (R.k == k) & (R.model == "sage") & (R.precision == prec) & (R["shift"] == shift) & (R.level == level)]
                if s.empty:
                    cells += ["--"] * 3
                    continue
                worst = f" ({100*s.worst_lac_orig_coverage.mean():.0f})" if shift == "fail" else ""
                cells += [f"{100*s.lac_orig_coverage.mean():.1f}{worst}", f"{100*s.lac_recal_coverage.mean():.1f}",
                          f"{s.lac_orig_size.mean():.1f}$\\to${s.lac_recal_size.mean():.1f}"]
                md.append(f"| {net} k={k} | {label} | {prec} | orig {100*s.lac_orig_coverage.mean():.1f}{worst} | recal "
                          f"{100*s.lac_recal_coverage.mean():.1f} | size {s.lac_orig_size.mean():.1f}->{s.lac_recal_size.mean():.1f} | top1 {100*s.top1.mean():.1f} |")
            lead = f"\\multirow{{3}}{{*}}{{{NETNAME[net]}, $k$={k}}}" if not lead_done else ""
            lead_done = True
            rows.append(f"{lead} & {label} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    header = ("& & \\multicolumn{3}{c}{FP32} & \\multicolumn{3}{c}{INT8-D} \\\\\n"
              "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
              "Setting & Shift & Orig. & Recal. & Size & Orig. & Recal. & Size \\\\")
    cap = ("LeakSAGE search-zone coverage (\\%) under deployment shift, target 90\\%. Orig.\\ = threshold calibrated under nominal "
           "conditions (for sensor failures: mean over failure combinations, worst combination in brackets); "
           "Recal.\\ = recalibrated under the shift. Size = mean zone size, original $\\to$ recalibrated.")
    open(f"{OUT_T}/shift.tex", "w").write(wrap(rows, header, "llcccccc", cap, "tab:shift"))


def fig_noise(R):
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.15), sharey=True)
    for ax, (net, k) in zip(axes, [("hanoi", 7), ("net3", 11)]):
        for prec, ls in [("fp32", "-"), ("int8d", "--")]:
            s = R[(R.network == net) & (R.k == k) & (R.model == "sage") & (R["shift"] == "noise") & (R.precision == prec)]
            if s.empty:
                continue
            g = s.groupby("level")
            lv = np.array(sorted(g.groups))
            for col, c, lab in [("lac_orig_coverage", "#d62828", "nominal calib."), ("lac_recal_coverage", "#1d3557", "recalibrated")]:
                ax.plot(lv, 100 * g[col].mean().values, ls, marker="o", ms=2.5, lw=1, c=c,
                        label=f"{lab} ({PREC[prec]})")
        ax.axhline(90, c="grey", lw=0.6, ls=":")
        ax.axvline(0.1, c="grey", lw=0.5, ls=":")
        ax.set_title(f"{NETNAME[net]}, $k$={k}", fontsize=8)
        ax.set_xlabel("Noise $\\sigma$ at test (m)")
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Coverage (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=5.5, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, rect=(0, 0.17, 1, 1))
    fig.savefig(f"{OUT_F}/noise.pdf")
    plt.close(fig)


def main():
    os.makedirs(OUT_T, exist_ok=True)
    os.makedirs(OUT_F, exist_ok=True)
    E = jl("results/edge.jsonl").drop_duplicates(["network", "k", "seed", "model"], keep="last")
    R = jl("results/robust.jsonl").drop_duplicates(["network", "k", "seed", "model", "precision", "shift", "level"], keep="last")
    RAM = jl("results/ram.jsonl")
    md = ["# Paper 2 results summary", "", f"max |torch - onnx fp32| logit diff: {E.max_abs_diff_torch_onnx.max():.2e}", "",
          "## Deployment cost", ""]
    table_cost(E, RAM, md)
    md += ["", "## Coverage under quantization (LAC, alpha=0.1)", ""]
    table_quant_cov(E, md)
    md += ["", "## Shift (LeakSAGE)", ""]
    table_shift(R, md)
    md += ["", "## Noise sweep (LeakSAGE, LAC)", ""]
    for (net, k, prec, lvl), s in R[(R.model == "sage") & (R["shift"] == "noise")].groupby(["network", "k", "precision", "level"]):
        md.append(f"| {net} k={k} | {prec} | sigma {lvl} | orig {100*s.lac_orig_coverage.mean():.1f} size {s.lac_orig_size.mean():.1f} | "
                  f"recal {100*s.lac_recal_coverage.mean():.1f} size {s.lac_recal_size.mean():.1f} | top1 {100*s.top1.mean():.1f} |")
    fig_noise(R)
    open("results/summary_p2.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
