#!/usr/bin/env python3
"""Reproduce the analysis, tables, and vector figures from the merged full-validation results."""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
MODELS = ["llama3b", "qwen3b", "ministral3b"]
MN = {"llama3b": "Llama-3.2-3B", "qwen3b": "Qwen2.5-3B", "ministral3b": "Ministral-3-3B"}
P = ["K:EP2|V:EP2", "K:EP2|V:e0.82_a3", "K:e0.82_a3|V:EP2", "K:e0.82_a3|V:e0.82_a3"]
SHORT = {P[0]: "H/H", P[1]: "H/S", P[2]: "S/H", P[3]: "S/S"}
TESTS = ["wiki_test", "c4_val"]
DN = {"wiki_test": "WikiText-2", "c4_val": "C4"}
CAL = ["wiki_train_ho", "c4_train", "wiki_val8"]

def select(idx, m, source, normalized=False):
    scores = []
    for p in P:
        score = 0.0
        for R in (0, 128):
            v = idx[(m, p, R, "KV", source)]["nll"]
            if normalized:
                v /= np.mean([idx[(m, q, R, "KV", source)]["nll"] for q in P])
            score += 0.5 * v
        scores.append(float(score))
    return P[int(np.argmin(scores))], scores

def contrast(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(0)
    ids = rng.integers(0, len(d), size=(5000, len(d)))
    bs = d[ids].mean(axis=1)
    return dict(delta_nll=float(d.mean()),
                relative_ppl_pct=float(100 * (math.exp(d.mean()) - 1)),
                ci95_pct=[float(100 * (math.exp(x) - 1)) for x in np.percentile(bs, [2.5, 97.5])])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "results/full_validation_results.json")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads(args.input.read_text())
    if d.get("status") != "complete":
        raise RuntimeError("Expected a completed full-validation result")
    idx = {(r["model"], r["method"], r["R"], r["role"], r["set"]): r for r in d["ppl"]}

    def row(m, p, R, s, role="KV"):
        return idx[(m, p, R, role, s)]

    selected, selections = {}, {}
    for m in MODELS:
        selected[m], scores = select(idx, m, "wiki_train_ho")
        selections[m] = dict(primary=selected[m], scores=dict(zip(P, scores)), alternatives={})
        for src in CAL:
            for norm in (False, True):
                selections[m]["alternatives"][src + ("|normalized" if norm else "|mean_nll")] = select(idx, m, src, norm)[0]
        rng = np.random.default_rng(1)
        mats = np.array([0.5 * (np.array(row(m, p, 0, "wiki_train_ho")["per_seq"]) +
                                np.array(row(m, p, 128, "wiki_train_ho")["per_seq"])) for p in P])
        counts = {p: 0 for p in P}
        for _ in range(2000):
            ids = rng.integers(0, mats.shape[1], mats.shape[1])
            counts[P[int(np.argmin(mats[:, ids].mean(axis=1)))]] += 1
        selections[m]["bootstrap_frequency"] = {p: c / 2000 for p, c in counts.items()}

    cells = []
    for m in MODELS:
        for s in TESTS:
            for R in (0, 128):
                p = selected[m]
                a = row(m, p, R, s)
                oracle = min(P, key=lambda q: row(m, q, R, s)["nll"])
                per_r = min(P, key=lambda q: row(m, q, R, "wiki_train_ho")["nll"])
                aoe = d["aoe"][m + "|wiki_train_ho"]["mean"]
                aoe_p = min(P, key=lambda q: aoe["KV:%s|R%d" % (q, R)])
                role_aoe = {}
                for role in ("K", "V"):
                    role_aoe[role] = min(["EP2", "e0.82_a3"], key=lambda b: aoe["%sonly:%s|R%d" % (role, b, R)])
                role_aoe_p = "K:%s|V:%s" % (role_aoe["K"], role_aoe["V"])
                role_nll = {}
                for role in ("K", "V"):
                    role_nll[role] = min(["EP2", "e0.82_a3"], key=lambda b: row(m, b, R, "wiki_train_ho", role)["nll"])
                role_nll_p = "K:%s|V:%s" % (role_nll["K"], role_nll["V"])
                runner = min([q for q in P if q != p], key=lambda q: row(m, q, R, s)["nll"])
                c = dict(model=m, dataset=s, R=R, selected=p, oracle=oracle,
                         fp16=row(m, "FP16", 128, s)["ppl"],
                         kivi=row(m, "KIVI", R, s)["ppl"],
                         ppl={q: row(m, q, R, s)["ppl"] for q in P},
                         comparisons={name: contrast(a["per_seq"], row(m, q, R, s)["per_seq"])
                                      for name, q in [("KIVI", "KIVI"), ("EP2", P[0]), ("Soft82", P[3]), ("runner_up", runner)]},
                         alternatives={})
                for name, q in [("per_model_per_R", per_r), ("joint_aoe", aoe_p),
                                ("role_aoe", role_aoe_p), ("role_nll", role_nll_p),
                                ("global_H_S", P[1])]:
                    c["alternatives"][name] = dict(pair=q, ppl=row(m, q, R, s)["ppl"],
                        regret_pct=float(100 * (row(m, q, R, s)["ppl"] / row(m, oracle, R, s)["ppl"] - 1)))
                cells.append(c)

    summary = {}
    for name, getter in [
        ("KIVI", lambda c: c["kivi"]), ("EP2", lambda c: c["ppl"][P[0]]),
        ("Soft82", lambda c: c["ppl"][P[3]])
    ]:
        vals = [c["comparisons"][name]["delta_nll"] for c in cells]
        summary[name] = dict(
            geometric_mean_ppl_change_pct=float(100 * (math.exp(np.mean(vals)) - 1)),
            wins=sum(v < -1e-12 for v in vals), ties=sum(abs(v) <= 1e-12 for v in vals),
            significant_wins=sum(c["comparisons"][name]["ci95_pct"][1] < 0 for c in cells))
    alternatives = {}
    for name in cells[0]["alternatives"]:
        regrets = [c["alternatives"][name]["regret_pct"] for c in cells]
        alternatives[name] = dict(matches=sum(c["alternatives"][name]["pair"] == c["oracle"] for c in cells),
                                  mean_regret_pct=float(np.mean(regrets)), max_regret_pct=float(max(regrets)))
    result = dict(selections=selections, cells=cells, summary=summary, alternatives=alternatives,
                  primary_matches=sum(c["selected"] == c["oracle"] for c in cells))
    (out / "analysis.json").write_text(json.dumps(result, indent=2))

    with open(out / "test_perplexity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "dataset", "R", "FP16", "KIVI", "H/H", "H/S", "S/H", "S/S", "selected"])
        for c in cells:
            w.writerow([c["model"], c["dataset"], c["R"], c["fp16"], c["kivi"]] + [c["ppl"][p] for p in P] + [SHORT[c["selected"]]])

    tex = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Test perplexity under 2-bit KV-cache quantization. H denotes EP2-MSE and S denotes Soft82; pairs are ordered as K/V. Bold values indicate the pairing selected on held-out calibration data.}",
        r"\label{tab:main}", r"\begin{tabular}{llrccccccc}", r"\toprule",
        r"Model & Dataset & $R$ & FP16 & KIVI & H/H & H/S & S/H & S/S & Selected \\", r"\midrule"]
    for i, c in enumerate(cells):
        if i and i % 4 == 0:
            tex.append(r"\midrule")
        vals = []
        for p in P:
            v = "%.2f" % c["ppl"][p]
            vals.append(r"\textbf{" + v + "}" if p == c["selected"] else v)
        tex.append(" & ".join([MN[c["model"]], DN[c["dataset"]], str(c["R"]), "%.2f" % c["fp16"], "%.2f" % c["kivi"]]
                              + vals + [SHORT[c["selected"]]]) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "table_main.tex").write_text("\n".join(tex) + "\n")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                         "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
    colors = ["#7F7F7F", "#0072B2", "#E69F00", "#009E73"]

    def save(fig, name):
        fig.savefig(out / (name + ".pdf"))
        fig.savefig(out / (name + ".png"), dpi=180)
        plt.close(fig)

    # Figure 1: offline selection and inference.
    fig, ax = plt.subplots(figsize=(7.0, 2.25))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
    boxes = [
        (0.05, 1.55, 2.15, 1.15, "Codebook fitting\nWikiText-2 train\nsequences 1–4", "#E8EEF5"),
        (2.65, 1.55, 2.15, 1.15, "Candidate pairings\n" + r"$Q_K,Q_V\in\{H,S\}$" + "\nfour combinations", "#E8EEF5"),
        (5.25, 1.55, 2.25, 1.15, "Held-out calibration\njoint NLL at\n" + r"$R=0$ and $R=128$", "#FFF0D9"),
        (7.95, 1.55, 2.00, 1.15, "One fixed pairing\nper model\n" + r"$(Q_K^*,Q_V^*)$", "#DDF1E8"),
        (2.65, 0.12, 4.85, 0.85, "Inference: shared pairing across layers,\ndatasets, and residual-window settings", "#DDF1E8"),
    ]
    for x, y, w, h, t, col in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    facecolor=col, edgecolor="#444444", linewidth=0.8))
        ax.text(x+w/2, y+h/2, t, ha="center", va="center", fontsize=8.5)
    for x1, x2 in [(2.23, 2.60), (4.83, 5.20), (7.53, 7.90)]:
        ax.annotate("", xy=(x2, 2.12), xytext=(x1, 2.12), arrowprops=dict(arrowstyle="->", lw=1, color="#333333"))
    ax.plot([8.95, 8.95, 7.56], [1.50, 0.55, 0.55], color="#333333", lw=1)
    ax.annotate("", xy=(7.53, 0.55), xytext=(7.75, 0.55), arrowprops=dict(arrowstyle="->", lw=1, color="#333333"))
    ax.text(1.1, 0.55, "Storage: 2.25 bits\nper quantized element", ha="center", va="center", fontsize=8.5)
    save(fig, "fig1_method")

    # Figure 2: all candidate pairings relative to EP2.
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.65), sharey=True)
    labels = ["Wiki\n" + r"$R=0$", "Wiki\n" + r"$R=128$", "C4\n" + r"$R=0$", "C4\n" + r"$R=128$"]
    for ax, m in zip(axes, MODELS):
        cs = [c for c in cells if c["model"] == m]
        x = np.arange(4)
        for j, p in enumerate(P):
            vals = [100 * (c["ppl"][p] / c["ppl"][P[0]] - 1) for c in cs]
            bars = ax.bar(x + (j-1.5)*0.19, vals, width=0.18, color=colors[j], label=SHORT[p], edgecolor="none")
            for k, c in enumerate(cs):
                if c["selected"] == p:
                    ax.plot(x[k] + (j-1.5)*0.19, vals[k]-3.2, marker="v", color="black", markersize=3.5, clip_on=False)
        ax.axhline(0, color="#333333", lw=0.7)
        ax.set_xticks(x, labels, fontsize=6.7)
        ax.set_title(MN[m])
        ax.grid(axis="y", alpha=0.22, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Perplexity change vs. H/H (%)")
    axes[0].set_ylim(-65, 23)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, ["K/V = " + l for l in labs], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig2_pairings")

    # Figure 3: calibration criterion mismatch.
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
    for ax, m in zip(axes, MODELS):
        aoe = d["aoe"][m + "|wiki_train_ho"]["mean"]
        xs, ys = [], []
        for j, p in enumerate(P):
            xx = 100 * (math.exp(np.mean([row(m, p, R, "wiki_train_ho")["nll"] -
                                         row(m, P[0], R, "wiki_train_ho")["nll"] for R in (0, 128)])) - 1)
            yy = 100 * (np.mean([aoe["KV:%s|R%d" % (p, R)] / aoe["KV:%s|R%d" % (P[0], R)] for R in (0, 128)]) - 1)
            ax.scatter(yy, xx, s=85 if p == selected[m] else 40, color=colors[j],
                       marker="*" if p == selected[m] else "o", zorder=3, label=SHORT[p])
            offsets = {0: (4, 4), 1: (4, -11), 2: (-18, 5), 3: (4, 4)}
            ax.annotate(SHORT[p], (yy, xx), xytext=((4, 5) if (m == "qwen3b" and j == 1) else offsets[j]), textcoords="offset points", fontsize=7.5)
        ax.axhline(0, color="#999999", lw=0.6, zorder=0)
        ax.axvline(0, color="#999999", lw=0.6, zorder=0)
        ax.margins(x=0.25, y=0.22)
        ax.set_title(MN[m])
        ax.set_xlabel("AOE change vs. H/H (%)")
        ax.grid(alpha=0.2, lw=0.6)
    axes[0].set_ylabel("Calibration PPL change\nvs. H/H (%)")
    fig.tight_layout()
    save(fig, "fig3_calibration_criteria")

    # Figure 4: paired confidence intervals.
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    y = np.arange(len(cells))
    for j, (name, col, marker) in enumerate([("KIVI", "#D55E00", "o"), ("EP2", "#555555", "s"), ("Soft82", "#009E73", "^")]):
        yy = y + (j-1)*0.23
        vals = np.array([c["comparisons"][name]["relative_ppl_pct"] for c in cells])
        ci = np.array([c["comparisons"][name]["ci95_pct"] for c in cells])
        ax.errorbar(vals, yy, xerr=np.vstack([vals-ci[:, 0], ci[:, 1]-vals]), fmt=marker,
                    color=col, markersize=3.5, lw=0.9, capsize=1.8,
                    label={"KIVI": "vs. KIVI", "EP2": "vs. H/H", "Soft82": "vs. S/S"}[name])
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(y, ["%s | %s | R=%d" % (MN[c["model"]], DN[c["dataset"]], c["R"]) for c in cells])
    ax.invert_yaxis()
    ax.set_xlabel("Perplexity change of selected pairing (%)")
    ax.grid(axis="x", alpha=0.22, lw=0.6)
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "fig4_confidence_intervals")

    print(json.dumps(dict(selections=selections, summary=summary, alternatives=alternatives,
                          primary_matches=result["primary_matches"]), indent=2))
    for c in cells:
        print(c["model"], c["dataset"], c["R"],
              " ".join("%s:%+.2f%%[%+.2f,%+.2f]" % (k, v["relative_ppl_pct"], *v["ci95_pct"])
                       for k, v in c["comparisons"].items()))

if __name__ == "__main__":
    main()
