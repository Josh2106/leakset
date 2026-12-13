"""Build every table and figure of Paper 1 directly from results/*.jsonl.

Outputs: paper1/tables/*.tex, paper1/figs/*.pdf and results/summary_p1.md
(human-readable). No number in the paper is typed by hand.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import Net  # noqa: E402
from conformal import run_conformal  # noqa: E402

OUT_T, OUT_F = "paper1/tables", "paper1/figs"
NAMES = {"sens": "Sensitivity", "rf": "RF", "mlp": "MLP", "gcn": "GCN", "sage": "LeakSAGE (ours)"}
ORDER = ["sens", "rf", "mlp", "gcn", "sage"]
NETNAME = {"hanoi": "Hanoi", "net3": "Net3"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def jl(path):
    with open(path) as f:
        return pd.DataFrame([json.loads(x) for x in f if x.strip()])


def ms(s, pct=False, d=1):
    m, sd = s.mean(), s.std(ddof=1) if len(s) > 1 else 0.0
    if pct:
        m, sd = 100 * m, 100 * sd
    return f"{m:.{d}f}$\\pm${sd:.{d}f}"


def bold_best(cells, vals, higher=True):
    i = int(np.nanargmax(vals) if higher else np.nanargmin(vals))
    cells[i] = "\\textbf{" + cells[i] + "}"
    return cells


def table_point(P, md):
    rows = []
    for net, ks in [("hanoi", [4, 7]), ("net3", [6, 11])]:
        for k in ks:
            sub = P[(P.network == net) & (P.k == k)]
            cols = {"top1": [], "top5": [], "atd_hops": [], "atd_m": []}
            raw = {c: [] for c in cols}
            for m in ORDER:
                s = sub[sub.model == m]
                cols["top1"].append(ms(s.top1, True)); raw["top1"].append(s.top1.mean())
                cols["top5"].append(ms(s.top5, True)); raw["top5"].append(s.top5.mean())
                cols["atd_hops"].append(ms(s.atd_hops, d=2)); raw["atd_hops"].append(s.atd_hops.mean())
                cols["atd_m"].append(f"{s.atd_m.mean():.0f}"); raw["atd_m"].append(s.atd_m.mean())
            for c, hi in [("top1", True), ("top5", True), ("atd_hops", False), ("atd_m", False)]:
                cols[c] = bold_best(cols[c], raw[c], hi)
            for i, m in enumerate(ORDER):
                lead = f"\\multirow{{5}}{{*}}{{{NETNAME[net]}, $k$={k}}}" if i == 0 else ""
                rows.append(f"{lead} & {NAMES[m]} & {cols['top1'][i]} & {cols['top5'][i]} & {cols['atd_hops'][i]} & {cols['atd_m'][i]} \\\\")
                md.append(f"| {NETNAME[net]} k={k} | {NAMES[m]} | {100*raw['top1'][i]:.1f} | {100*raw['top5'][i]:.1f} | {raw['atd_hops'][i]:.2f} | {raw['atd_m'][i]:.0f} |")
            rows.append("\\midrule")
    rows = rows[:-1]
    tex = ("\\begin{table}[t]\n\\centering\n\\caption{Point localization on the test set (mean$\\pm$std over 5 seeds). "
           "Top-1/Top-5 in \\%; ATD = average topological distance between predicted and true leak.}\n"
           "\\label{tab:point}\n\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\columnwidth}{!}{%\n"
           "\\begin{tabular}{llcccc}\n\\toprule\nSetting & Model & Top-1 & Top-5 & ATD (hops) & ATD (m) \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    open(f"{OUT_T}/point.tex", "w").write(tex)


def table_sets(C, md, alpha=0.1):
    """Search-set quality per model at alpha=0.1 with the LAC score (no diffusion)."""
    rows = []
    sub0 = C[(C.alpha == alpha) & (C.method == "lac") & (C.diffusion == 0.0)]
    for net, ks in [("hanoi", [4, 7]), ("net3", [6, 11])]:
        for k in ks:
            sub = sub0[(sub0.network == net) & (sub0.k == k)]
            nj = 31 if net == "hanoi" else 92
            cells = {"cov": [], "size": [], "len": [], "conn": []}
            raw = {c: [] for c in cells}
            for m in ORDER:
                s = sub[sub.model == m]
                cells["cov"].append(ms(s.coverage, True)); raw["cov"].append(s.coverage.mean())
                cells["size"].append(f"{s['size'].mean():.1f} ({100*s.size_frac.mean():.0f}\\%)"); raw["size"].append(s["size"].mean())
                cells["len"].append(f"{s.length_m.mean()/1000:.1f}"); raw["len"].append(s.length_m.mean())
                cells["conn"].append(f"{100*s.connected.mean():.0f}"); raw["conn"].append(s.connected.mean())
            cells["size"] = bold_best(cells["size"], raw["size"], False)
            cells["len"] = bold_best(cells["len"], raw["len"], False)
            for i, m in enumerate(ORDER):
                lead = f"\\multirow{{5}}{{*}}{{{NETNAME[net]}, $k$={k}}}" if i == 0 else ""
                rows.append(f"{lead} & {NAMES[m]} & {cells['cov'][i]} & {cells['size'][i]} & {cells['len'][i]} & {cells['conn'][i]} \\\\")
                md.append(f"| {NETNAME[net]} k={k} | {NAMES[m]} | cov {100*raw['cov'][i]:.1f} | size {raw['size'][i]:.1f}/{nj} | len {raw['len'][i]/1000:.1f} km | conn {100*raw['conn'][i]:.0f}% |")
            rows.append("\\midrule")
    rows = rows[:-1]
    tex = ("\\begin{table}[t]\n\\centering\n\\caption{Conformal search zones at target coverage 90\\% ($\\alpha=0.1$, LAC score). "
           "Size = mean number of candidate junctions (share of network); Length = pipe length to inspect (km); "
           "Conn.\\ = \\% of zones that are connected.}\n\\label{tab:sets}\n\\setlength{\\tabcolsep}{3pt}\n"
           "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{llcccc}\n\\toprule\n"
           "Setting & Model & Coverage (\\%) & Size & Length & Conn. \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    open(f"{OUT_T}/sets.tex", "w").write(tex)


def table_scores(C, md, model="sage", alpha=0.1):
    """Score function x diffusion comparison for our model."""
    rows = []
    sub0 = C[(C.alpha == alpha) & (C.model == model)]
    for net, ks in [("hanoi", [4, 7]), ("net3", [6, 11])]:
        for k in ks:
            sub = sub0[(sub0.network == net) & (sub0.k == k)]
            for i, method in enumerate(["lac", "aps", "raps"]):
                s0 = sub[(sub.method == method) & (sub.diffusion == 0.0)]
                s1 = sub[(sub.method == method) & (sub.diffusion_tuned)]
                # seeds where tuning picked lambda=0 fall back to the undiffused record
                s1 = pd.concat([s1, s0[~s0.seed.isin(s1.seed)]])
                lead = f"\\multirow{{3}}{{*}}{{{NETNAME[net]}, $k$={k}}}" if i == 0 else ""
                rows.append(f"{lead} & {method.upper()} & {ms(s0.coverage, True)} & {s0['size'].mean():.1f} & "
                            f"{100*s0.connected.mean():.0f} & {ms(s1.coverage, True)} & {s1['size'].mean():.1f} & "
                            f"{100*s1.connected.mean():.0f} & {s1.diffusion.mean():.2f} \\\\")
                for s, name in ((s0, method.upper()), (s1, method.upper() + " +diff.")):
                    md.append(f"| {NETNAME[net]} k={k} | {name} | cov {100*s.coverage.mean():.1f} | size {s['size'].mean():.1f} | conn {100*s.connected.mean():.0f}% | lam {s.diffusion.mean():.2f} |")
            rows.append("\\midrule")
    rows = rows[:-1]
    tex = ("\\begin{table}[t]\n\\centering\n\\caption{Conformity scores without and with hydraulic score diffusion for LeakSAGE at $\\alpha=0.1$. "
           "Cov.\\ = coverage (\\%), Conn.\\ = \\% connected zones, $\\bar\\lambda_d$ = mean diffusion weight selected on validation data.}\n\\label{tab:scores}\n"
           "\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{llccccccc}\n\\toprule\n"
           " & & \\multicolumn{3}{c}{No diffusion} & \\multicolumn{4}{c}{With diffusion} \\\\\n"
           "\\cmidrule(lr){3-5}\\cmidrule(lr){6-9}\n"
           "Setting & Score & Cov. & Size & Conn. & Cov. & Size & Conn. & $\\bar\\lambda_d$ \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    open(f"{OUT_T}/scores.tex", "w").write(tex)


def fig_calibration(C):
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.7), sharey=True)
    for ax, (net, k) in zip(axes, [("hanoi", 7), ("net3", 11)]):
        sub = C[(C.network == net) & (C.k == k) & (C.method == "lac") & (C.diffusion == 0.0)]
        for m in ORDER:
            s = sub[sub.model == m].groupby("alpha").coverage.mean()
            ax.plot(1 - s.index, s.values, marker="o", ms=2.5, lw=0.9, label=NAMES[m].replace(" (ours)", ""))
        ax.plot([0.75, 1], [0.75, 1], "k--", lw=0.6)
        ax.set_xlim(0.77, 0.97); ax.set_ylim(0.77, 0.97)
        ax.set_title(f"{NETNAME[net]}, $k$={k}", fontsize=8)
        ax.set_xlabel("Target coverage $1-\\alpha$")
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Empirical coverage")
    axes[0].legend(fontsize=5.5, loc="upper left", frameon=False, handlelength=1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT_F}/calibration.pdf")
    plt.close(fig)


def fig_sweep(C, P):
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.75))
    for ax, net in zip(axes, ["hanoi", "net3"]):
        for m, st in [("mlp", "s--"), ("sage", "o-")]:
            sub = C[(C.network == net) & (C.model == m) & (C.alpha == 0.1) & (C.method == "lac") & (C.diffusion == 0.0)
                    & (C.noise == 0.1) & (C.fail_sensor == 0)]
            g = sub.groupby("k").size_frac.agg(["mean", "std"]).sort_index()
            ax.errorbar(g.index, 100 * g["mean"], yerr=100 * g["std"].fillna(0), fmt=st, ms=2.5, lw=0.9, capsize=1.5,
                        label=NAMES[m].replace(" (ours)", ""))
        ax.set_title(NETNAME[net], fontsize=8)
        ax.set_xlabel("Number of sensors $k$")
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Zone size (% junctions)")
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT_F}/sweep.pdf")
    plt.close(fig)


def fig_zone_map(alpha=0.1):
    """Hanoi map with one test scenario's 90% search zone (LeakSAGE, k=7, seed 0)."""
    net = Net("hanoi")
    z = np.load("results/probs/main_hanoi_k7_s0_n0.1_f0_j0.05_sage.npz")
    _, sets = run_conformal(z["P_cal"], z["y_cal"], z["P_test"], z["y_test"], net, alpha, "lac", 0.0, seed=0)
    sizes = sets.sum(1)
    covered = sets[np.arange(len(sizes)), z["y_test"]]
    # pick a covered scenario whose zone size equals the median size
    med = int(np.median(sizes))
    cand = np.flatnonzero(covered & (sizes == med))
    i = int(cand[0]) if len(cand) else int(np.argmin(np.abs(sizes - med)))
    rec = json.load(open("results/p1_sensors.json"))["hanoi_7_0"] if os.path.exists("results/p1_sensors.json") else None
    wn = net.wn
    pos = {n: wn.get_node(n).coordinates for n in net.nodes}
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for _, link in wn.links():
        a, b = pos[link.start_node_name], pos[link.end_node_name]
        ax.plot([a[0], b[0]], [a[1], b[1]], color="0.6", lw=0.8, zorder=1)
    J = net.junctions
    xs = np.array([pos[j][0] for j in J]); ys = np.array([pos[j][1] for j in J])
    inset = sets[i]
    ax.scatter(xs[~inset], ys[~inset], s=10, c="white", edgecolors="0.4", lw=0.5, zorder=2, label="Junction")
    ax.scatter(xs[inset], ys[inset], s=18, c="#f4a261", edgecolors="#9c4a00", lw=0.5, zorder=3, label="90% search zone")
    if rec:
        si = [J.index(s) for s in rec]
        ax.scatter(xs[si], ys[si], s=34, marker="s", facecolors="none", edgecolors="#1d3557", lw=1.0, zorder=4, label="Sensor")
    t = z["y_test"][i]
    ax.scatter([xs[t]], [ys[t]], s=55, marker="*", c="#d62828", zorder=5, label="True leak")
    for r in wn.reservoir_name_list:
        ax.scatter([pos[r][0]], [pos[r][1]], s=30, marker="^", c="#2a9d8f", zorder=4, label="Reservoir")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, ncol=5, handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout(pad=0.2)
    fig.savefig(f"{OUT_F}/zone_map.pdf")
    plt.close(fig)
    return {"scenario": i, "zone_size": int(sizes[i]), "median_size": med}


def table_mondrian(md, model="sage"):
    """Coverage of the smallest-leak tercile: marginal vs leak-flow-conditional (Mondrian)."""
    if not os.path.exists("results/mondrian.jsonl"):
        return
    M = jl("results/mondrian.jsonl")
    M = M[M.model == model]
    cols = [("marginal", "Marginal"), ("mondrian_e0.0", "Mondrian, exact"),
            ("mondrian_e0.2", "Mondrian, 20\\% err."), ("mondrian_e0.4", "Mondrian, 40\\% err.")]
    rows = []
    for net, ks in [("hanoi", [4, 7]), ("net3", [6, 11])]:
        for k in ks:
            sub = M[(M.network == net) & (M.k == k)]
            cells = []
            for v, _ in cols:
                s = sub[sub.variant == v]
                cells.append(f"{100*s.cov_bin0.mean():.1f} / {s['size'].mean():.1f}")
            rows.append(f"{NETNAME[net]}, $k$={k} & " + " & ".join(cells) + " \\\\")
            md.append(f"| {NETNAME[net]} k={k} | " + " | ".join(f"{v}: small-cov {100*sub[sub.variant==v].cov_bin0.mean():.1f} "
                      f"all-cov {100*sub[sub.variant==v].coverage.mean():.1f} size {sub[sub.variant==v]['size'].mean():.1f} "
                      f"bins {100*sub[sub.variant==v].cov_bin1.mean():.1f}/{100*sub[sub.variant==v].cov_bin2.mean():.1f}" for v, _ in cols) + " |")
    tex = ("\\begin{table}[t]\n\\centering\n"
           "\\caption{Leak-flow-conditional (Mondrian) calibration, LeakSAGE, $\\alpha=0.1$. "
           "Each cell: coverage (\\%) on the smallest third of leaks / mean zone size over all leaks. "
           "Err.\\ = log-normal error of the inlet-flow leak estimate.}\n"
           "\\label{tab:mondrian}\n\\setlength{\\tabcolsep}{3pt}\n"
           "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{lcccc}\n\\toprule\n"
           "Setting & " + " & ".join(c for _, c in cols) + " \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    open(f"{OUT_T}/mondrian.tex", "w").write(tex)


def main():
    os.makedirs(OUT_T, exist_ok=True)
    os.makedirs(OUT_F, exist_ok=True)
    P = jl("results/main.jsonl")
    C = jl("results/conformal.jsonl")
    Pm = P[(P.tag == "main") & (P.noise == 0.1) & (P.fail_sensor == 0) & (P.jitter == 0.05)]
    Cm = C[(C.tag == "main") & (C.noise == 0.1) & (C.fail_sensor == 0) & (C.jitter == 0.05)]
    Pm = Pm.drop_duplicates(["network", "k", "seed", "model"], keep="last")
    Cm = Cm.drop_duplicates(["network", "k", "seed", "model", "alpha", "method", "diffusion"], keep="last")
    sensors = {f"{r.network}_{r.k}_{r.seed}": r.sensors for r in Pm[Pm.model == "sage"].itertuples()}
    json.dump(sensors, open("results/p1_sensors.json", "w"), indent=1)

    md = ["# Paper 1 results summary", "", "## Point metrics (top1 %, top5 %, ATD hops, ATD m)", ""]
    table_point(Pm, md)
    md += ["", "## Sets at alpha=0.1, LAC", ""]
    table_sets(Cm, md)
    md += ["", "## Scores x diffusion (LeakSAGE, alpha=0.1)", ""]
    table_scores(Cm, md)
    md += ["", "## Mondrian (leak-flow-conditional), LeakSAGE", ""]
    table_mondrian(md)
    fig_calibration(Cm)
    Cs = C[C.tag.isin(["main", "sweep"]) & (C.noise == 0.1) & (C.fail_sensor == 0) & (C.jitter == 0.05)]
    Cs = Cs.drop_duplicates(["network", "k", "seed", "model", "alpha", "method", "diffusion"], keep="last")
    if (Cs.tag == "sweep").any():
        fig_sweep(Cs, Pm)
        md += ["", "## Sweep: 90% LAC zone size (% junctions) by k", ""]
        for net in ["hanoi", "net3"]:
            for m in ["mlp", "sage"]:
                g = Cs[(Cs.network == net) & (Cs.model == m) & (Cs.alpha == 0.1) & (Cs.method == "lac") & (Cs.diffusion == 0.0)].groupby("k")
                md.append(f"- {net} {m}: " + ", ".join(f"k={k}: {100*v.size_frac.mean():.0f}% (cov {100*v.coverage.mean():.1f})" for k, v in g))
    info = fig_zone_map()
    md += ["", f"Zone map example: {info}"]
    open("results/summary_p1.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
