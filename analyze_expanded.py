#!/usr/bin/env python3
"""Analysis, tables, and vector figures for model-specific K/V codebook selection.

Inputs (in results/):
  full_validation_results.json  : four-candidate full validation, including attention-output error (AOE)
  alpha0_ablation_results.json  : supplementary ablation adding the unweighted soft-endpoint codebook
Outputs (analysis_expanded/ by default): tables (.tex), figures (.pdf/.png), analysis_expanded.json.
Selection uses calibration data only; test data are used only for evaluation.
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
MODELS = ["llama3b", "qwen3b", "ministral3b"]
MN = {"llama3b": "Llama-3.2-3B", "qwen3b": "Qwen2.5-3B", "ministral3b": "Ministral-3-3B"}
BOOKS = ["EP2", "e0.82_a3", "e0.82_a0"]
BN = {"EP2": "H", "e0.82_a3": r"S$_3$", "e0.82_a0": r"S$_0$"}
BT = {"EP2": "H", "e0.82_a3": "S3", "e0.82_a0": "S0"}
P4 = ["K:EP2|V:EP2", "K:EP2|V:e0.82_a3", "K:e0.82_a3|V:EP2", "K:e0.82_a3|V:e0.82_a3"]
TESTS = ["wiki_test", "c4_val"]
DN = {"wiki_test": "WikiText-2", "c4_val": "C4"}

def pname(k, v):
    return "K:%s|V:%s" % (k, v)

def short(p):
    k, v = p.split("|")
    return BT[k[2:]] + "/" + BT[v[2:]]

def short_tex(p):
    k, v = p.split("|")
    return BN[k[2:]] + "/" + BN[v[2:]]

def contrast(a, b, n_boot=5000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return dict(delta_nll=float(d.mean()),
                relative_ppl_pct=float(100 * (math.exp(d.mean()) - 1)),
                ci95_pct=[float(100 * (math.exp(x) - 1)) for x in np.percentile(bs, [2.5, 97.5])])

def geo(ds):
    return float(100 * (math.exp(np.mean(ds)) - 1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", type=Path, default=ROOT / "results/full_validation_results.json")
    ap.add_argument("--alpha0", type=Path, default=ROOT / "results/alpha0_ablation_results.json")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis_expanded")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    F = json.loads(args.full.read_text())
    A = json.loads(args.alpha0.read_text())
    assert F["status"] == "complete" and A["status"] == "complete" and not A["errors"] and not F["errors"]
    P9 = A["protocol"]["primary_candidates"]
    idx = {}
    for r in A["previous_ppl"] + A["ppl"]:
        k = (r["model"], r["method"], r["R"], r["set"])
        if k in idx:
            assert abs(idx[k]["nll"] - r["nll"]) < 1e-12
        idx[k] = r
    fidx = {(r["model"], r["method"], r["R"], r["role"], r["set"]): r for r in F["ppl"]}
    for k, r in idx.items():
        kk = (k[0], k[1], k[2], "KV", k[3])
        if kk in fidx:
            assert abs(fidx[kk]["nll"] - r["nll"]) < 1e-9, k

    def row(m, p, R, s):
        return idx[(m, p, R, s)]

    def select(m, cands, src="wiki_train_ho", Rs=(0, 128), normalized=False):
        sc = {}
        for p in cands:
            vals = []
            for R in Rs:
                v = row(m, p, R, src)["nll"]
                if normalized:
                    v /= np.mean([row(m, q, R, src)["nll"] for q in cands])
                vals.append(v)
            sc[p] = float(np.mean(vals))
        return min(cands, key=lambda p: sc[p]), sc

    res = {"codebooks": A["fits"], "selection": {}, "cells": [], "summary": {}, "rules": {}}
    S9, S4 = {}, {}
    for m in MODELS:
        S9[m], sc9 = select(m, P9)
        S4[m], sc4 = select(m, P4)
        assert S9[m] == A["frozen_selection"][m]["pair"]
        sel = dict(expanded=S9[m], original=S4[m], scores9=sc9, scores4=sc4, alternatives={})
        for src in ("wiki_train_ho", "c4_train"):
            sel["alternatives"][src + "|mean_nll"] = select(m, P9, src)[0]
            sel["alternatives"][src + "|normalized"] = select(m, P9, src, normalized=True)[0]
            for R in (0, 128):
                sel["alternatives"]["%s|per_R%d" % (src, R)] = select(m, P9, src, (R,))[0]
        sel["alternatives"]["wiki_val8|original4"] = min(P4, key=lambda p: np.mean(
            [fidx[(m, p, R, "KV", "wiki_val8")]["nll"] for R in (0, 128)]))
        rng = np.random.default_rng(1)
        mats = np.array([0.5 * (np.array(row(m, p, 0, "wiki_train_ho")["per_seq"]) +
                                np.array(row(m, p, 128, "wiki_train_ho")["per_seq"])) for p in P9])
        cnt = {p: 0 for p in P9}
        for _ in range(2000):
            ids = rng.integers(0, mats.shape[1], mats.shape[1])
            cnt[P9[int(np.argmin(mats[:, ids].mean(axis=1)))]] += 1
        sel["bootstrap_frequency"] = {p: c / 2000 for p, c in cnt.items()}
        res["selection"][m] = sel

    # global fixed pairing chosen on calibration data (mean over models)
    gscore = {p: float(np.mean([select(m, P9)[1][p] for m in MODELS])) for p in P9}
    gpair = min(P9, key=gscore.get)
    res["global_fixed"] = dict(pair=gpair, scores=gscore)

    def aoe_pair(m, R=None):
        aoe = F["aoe"][m + "|wiki_train_ho"]["mean"]
        if R is None:
            return min(P4, key=lambda p: np.mean([aoe["KV:%s|R%d" % (p, RR)] for RR in (0, 128)]))
        return min(P4, key=lambda p: aoe["KV:%s|R%d" % (p, R)])

    for m in MODELS:
        for s in TESTS:
            for R in (0, 128):
                p = S9[m]
                a = row(m, p, R, s)
                o9 = min(P9, key=lambda q: row(m, q, R, s)["nll"])
                o4 = min(P4, key=lambda q: row(m, q, R, s)["nll"])
                comps = {
                    "original4": S4[m], "KIVI": "KIVI", "EP2": P4[0], "Soft82": P4[3],
                    "AOE": aoe_pair(m, R),
                    "c4_transfer": res["selection"][m]["alternatives"]["c4_train|mean_nll"],
                    "per_R": res["selection"][m]["alternatives"]["wiki_train_ho|per_R%d" % R],
                    "global_fixed": gpair, "oracle9": o9,
                }
                c = dict(model=m, dataset=s, R=R, selected=p, original=S4[m], oracle9=o9, oracle4=o4,
                         fp16=row(m, "FP16", 128, s)["ppl"],
                         ppl={q: row(m, q, R, s)["ppl"] for q in P9 + ["KIVI"]},
                         comparisons={})
                for name, q in comps.items():
                    cc = contrast(a["per_seq"], row(m, q, R, s)["per_seq"])
                    cc["pair"] = q
                    cc["regret_pct"] = float(100 * (row(m, q, R, s)["ppl"] / row(m, o9, R, s)["ppl"] - 1))
                    c["comparisons"][name] = cc
                c["selected_regret_pct"] = float(100 * (a["ppl"] / row(m, o9, R, s)["ppl"] - 1))
                res["cells"].append(c)

    cells = res["cells"]
    for name in cells[0]["comparisons"]:
        ds = [c["comparisons"][name]["delta_nll"] for c in cells]
        res["summary"][name] = dict(
            geometric_mean_ppl_change_pct=geo(ds),
            wins=int(sum(v < -1e-12 for v in ds)), ties=int(sum(abs(v) <= 1e-12 for v in ds)),
            losses=int(sum(v > 1e-12 for v in ds)),
            ci_below_zero=int(sum(c["comparisons"][name]["ci95_pct"][1] < 0 for c in cells)),
            ci_above_zero=int(sum(c["comparisons"][name]["ci95_pct"][0] > 0 for c in cells)))
    res["expanded_matches_oracle9"] = int(sum(c["selected"] == c["oracle9"] for c in cells))
    res["original_matches_oracle4"] = int(sum(c["original"] == c["oracle4"] for c in cells))
    res["selected_regret_mean_pct"] = float(np.mean([c["selected_regret_pct"] for c in cells]))
    res["selected_regret_max_pct"] = float(max(c["selected_regret_pct"] for c in cells))
    (out / "analysis_expanded.json").write_text(json.dumps(res, indent=2))

    # ---------------- tables ----------------
    def fmt(v):
        return "%.2f" % v

    # Table: fitted codebooks
    t = [r"\begin{table}[!htbp]", r"\centering", r"\small",
         r"\caption{Fitted reconstruction levels on the normalized interval $[-1,1]$. H: hard-endpoint codebook fitted by unweighted MSE; S$_3$: soft endpoints $e=0.82$ with tail weight $\alpha=3$; S$_0$: soft endpoints $e=0.82$ with $\alpha=0$. KIVI uses the equally spaced levels $\{\pm1,\ \pm1/3\}$.}",
         r"\label{tab:codebooks}", r"\setlength{\tabcolsep}{4pt}", r"\vspace{6pt}\resizebox{\linewidth}{!}{%", 
         r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{H} & \multicolumn{2}{c}{S$_3$} & \multicolumn{2}{c}{S$_0$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Model & K & V & K & V & K & V \\", r"\midrule"]
    for m in MODELS:
        vals = []
        for b in BOOKS:
            for role in ("K", "V"):
                lv = A["fits"][m][b][role]
                vals.append("$\\pm%.2f,\\ \\pm%.3f$" % (abs(lv[3]), abs(lv[2])))
        t.append(" & ".join([MN[m]] + vals) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}%",
         r"}", r"\end{table}"]
    (out / "table_codebooks.tex").write_text("\n".join(t) + "\n")

    # Table: main results
    cols = ["KIVI", P4[0], P4[3], "K:e0.82_a0|V:e0.82_a0"]
    t = [r"\begin{table}[!htbp]", r"\centering", r"\small",
         r"\caption{Test perplexity (lower is better). Sel.-4 is the pairing chosen by the four-candidate rule, Sel.-9 the pairing chosen by the nine-candidate rule; S$_0$/S$_0$ applies the unweighted soft-endpoint codebook to both roles. Bold marks the lowest value among the quantized configurations in each row, determined before rounding.}",
         r"\label{tab:main}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrccccccccc}", r"\toprule",
         r" & & & & & & & & \multicolumn{2}{c}{Sel.-4} & \multicolumn{2}{c}{Sel.-9} \\",
         r"\cmidrule(lr){9-10}\cmidrule(lr){11-12}",
         r"Model & Dataset & $R$ & FP16 & KIVI & H/H & S$_3$/S$_3$ & S$_0$/S$_0$ & PPL & Pair & PPL & Pair \\",
         r"\midrule"]
    for i, c in enumerate(cells):
        if i and i % 4 == 0:
            t.append(r"\midrule")
        vals = {q: c["ppl"][q] for q in cols}
        vals["o4"] = c["ppl"][c["original"]]
        vals["o9"] = c["ppl"][c["selected"]]
        best = min(vals.values())
        def cell(v):
            s = fmt(v)
            return r"\textbf{" + s + "}" if abs(v - best) < 1e-9 else s
        t.append(" & ".join([MN[c["model"]], DN[c["dataset"]], str(c["R"]), fmt(c["fp16"]),
                             cell(vals["KIVI"]), cell(vals[P4[0]]), cell(vals[P4[3]]), cell(vals["K:e0.82_a0|V:e0.82_a0"]),
                             cell(vals["o4"]), short_tex(c["original"]), cell(vals["o9"]), short_tex(c["selected"])]) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "table_main.tex").write_text("\n".join(t) + "\n")

    # Table: all nine candidates on test data
    t = [r"\begin{table}[!htbp]", r"\centering", r"\small",
         r"\caption{Test perplexity of all nine candidate pairings (K/V). Underlined values mark the pairing selected by the nine-candidate calibration rule; bold marks the lowest value in each row, determined before rounding.}",
         r"\label{tab:all}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llr" + "c" * 9 + "}", r"\toprule",
         r"Model & Dataset & $R$ & " + " & ".join(short_tex(p) for p in P9) + r" \\", r"\midrule"]
    for i, c in enumerate(cells):
        if i and i % 4 == 0:
            t.append(r"\midrule")
        best = min(c["ppl"][p] for p in P9)
        vals = []
        for p in P9:
            s = fmt(c["ppl"][p])
            if abs(c["ppl"][p] - best) < 1e-9:
                s = r"\textbf{" + s + "}"
            if p == c["selected"]:
                s = r"\underline{" + s + "}"
            vals.append(s)
        t.append(" & ".join([MN[c["model"]], DN[c["dataset"]], str(c["R"])] + vals) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "table_all_candidates.tex").write_text("\n".join(t) + "\n")

    # Table: calibration scores
    t = [r"\begin{table}[!htbp]", r"\centering", r"\small",
         r"\caption{Calibration objective $J$: equally weighted average of the joint mean NLL at $R=0$ and $R=128$ on the 32 held-out WikiText-2 training sequences. Bold marks the minimum among the nine candidates; the four-candidate rule minimizes over the first four columns.}",
         r"\label{tab:calib}", r"\begin{tabular}{l" + "c" * 9 + "}", r"\toprule",
         r"Model & " + " & ".join(short_tex(p) for p in P9) + r" \\", r"\midrule"]
    for m in MODELS:
        sc = res["selection"][m]["scores9"]
        best = min(sc.values())
        t.append(" & ".join([MN[m]] + [(r"\textbf{%.4f}" % sc[p]) if abs(sc[p] - best) < 1e-12 else "%.4f" % sc[p] for p in P9]) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "table_calibration.tex").write_text("\n".join(t) + "\n")

    # Table: paired comparisons
    names = [("original4", "Sel.-4"), ("AOE", "AOE sel."), ("KIVI", "KIVI"), ("EP2", "H/H"), ("Soft82", "S$_3$/S$_3$")]
    t = [r"\begin{table}[!htbp]", r"\centering", r"\small",
         r"\caption{Relative perplexity change (\%) of the nine-candidate selection against each comparison, with 95\% paired bootstrap confidence intervals over the 32 test sequences. Negative values favor the nine-candidate selection.}",
         r"\label{tab:contrasts}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\vspace{6pt}\resizebox{\linewidth}{!}{%", 
         r"\begin{tabular}{llr" + "c" * len(names) + "}", r"\toprule",
         r"Model & Dataset & $R$ & " + " & ".join("vs.\\ " + n[1] for n in names) + r" \\", r"\midrule"]
    for i, c in enumerate(cells):
        if i and i % 4 == 0:
            t.append(r"\midrule")
        vals = []
        for key, _ in names:
            cc = c["comparisons"][key]
            if abs(cc["delta_nll"]) < 1e-12 and cc["pair"] == c["selected"]:
                vals.append("$0$")
            else:
                vals.append("$%+.2f$ [$%+.2f, %+.2f$]" % (cc["relative_ppl_pct"], cc["ci95_pct"][0], cc["ci95_pct"][1]))
        t.append(" & ".join([MN[c["model"]], DN[c["dataset"]], str(c["R"])] + vals) + r" \\")
    t.append(r"\midrule")
    t.append(" & ".join([r"\multicolumn{3}{l}{Geometric mean}"] + ["$%+.2f$" % res["summary"][k]["geometric_mean_ppl_change_pct"] for k, _ in names]) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}%",
         r"}", r"\end{table}"]
    (out / "table_contrasts.tex").write_text("\n".join(t) + "\n")

    # Table: selection variants
    t = [r"\begin{table}[!htbp]", r"\centering", r"\small",
         r"\caption{Selection variants within the nine-candidate set. Frequencies are fractions of 2{,}000 bootstrap resamples of the 32 calibration sequences that select the primary pairing.}",
         r"\label{tab:variants}", r"\begin{tabular}{lccccc}", r"\toprule",
         r"Model & Primary & Normalized & C4-train calib. & Per-$R$ ($R{=}0$ / $R{=}128$) & Bootstrap freq. \\", r"\midrule"]
    for m in MODELS:
        al = res["selection"][m]["alternatives"]
        bf = res["selection"][m]["bootstrap_frequency"][S9[m]]
        t.append(" & ".join([MN[m], short_tex(S9[m]), short_tex(al["wiki_train_ho|normalized"]),
                             short_tex(al["c4_train|mean_nll"]),
                             short_tex(al["wiki_train_ho|per_R0"]) + " / " + short_tex(al["wiki_train_ho|per_R128"]),
                             "%.1f\\%%" % (100 * bf)]) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "table_variants.tex").write_text("\n".join(t) + "\n")

    # Appendix table: paired comparisons with selection variants
    t = ['\\begin{table}[!htbp]', '\\centering', '\\small', '\\caption{Relative perplexity change (\\%) of the nine-candidate selection against three selection variants, with 95\\% paired bootstrap confidence intervals over the 32 test sequences. Negative values favor the nine-candidate selection. A change of $0$ indicates that the variant selects the same pairing. Per-$R$: selection performed separately for each residual window on the WikiText-2 calibration set. C4 calib.: selection from the C4 training calibration set. Global: the single pairing S$_0$/S$_0$, which has the lowest calibration objective averaged over the three models.}', '\\label{tab:variant_contrasts}', '\\setlength{\\tabcolsep}{4pt}', '\\scalebox{0.82}{%', '\\begin{tabular}{llrcccccc}', '\\toprule', ' & & & \\multicolumn{2}{c}{Per-$R$} & \\multicolumn{2}{c}{C4 calib.} & \\multicolumn{2}{c}{Global S$_0$/S$_0$} \\\\', '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}', 'Model & Dataset & $R$ & Pair & Change [CI] & Pair & Change [CI] & Change [CI] \\\\', '\\midrule']
    for i, c in enumerate(cells):
        if i and i % 4 == 0:
            t.append('\\midrule')
        vals = [MN[c["model"]], DN[c["dataset"]], str(c["R"])]
        for key in ("per_R", "c4_transfer", "global_fixed"):
            cc = c["comparisons"][key]
            if key != "global_fixed":
                vals.append(short_tex(cc["pair"]))
            if abs(cc["delta_nll"]) < 1e-12 and cc["pair"] == c["selected"]:
                vals.append("$0$")
            else:
                vals.append('$%+.2f$ [$%+.2f, %+.2f$]' % (cc["relative_ppl_pct"], cc["ci95_pct"][0], cc["ci95_pct"][1]))
        t.append(" & ".join(vals) + ' \\\\')
    t.append('\\midrule')
    t.append('\\multicolumn{3}{l}{Geometric mean} & & $%+.2f$ & & $%+.2f$ & $%+.2f$ \\\\' % tuple(res["summary"][k]["geometric_mean_ppl_change_pct"] for k in ("per_R", "c4_transfer", "global_fixed")))
    t += ['\\bottomrule', '\\end{tabular}%', '}', '\\end{table}']
    (out / "table_variant_contrasts.tex").write_text('\n'.join(t) + '\n')

    with open(out / "test_perplexity_nine.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "dataset", "R", "FP16", "KIVI"] + [short(p) for p in P9] + ["selected9", "selected4"])
        for c in cells:
            w.writerow([c["model"], c["dataset"], c["R"], c["fp16"], c["ppl"]["KIVI"]] + [c["ppl"][p] for p in P9] + [short(c["selected"]), short(c["original"])])

    # ---------------- figures ----------------
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                         "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})

    def save(fig, name):
        fig.savefig(out / (name + ".pdf"))
        fig.savefig(out / (name + ".png"), dpi=170)
        plt.close(fig)

    # Figure 1: method overview
    fig = plt.figure(figsize=(7.0, 2.75))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 14); ax.set_ylim(0, 5.5); ax.axis("off")
    # codebook glyphs
    levels = {"EP2": (1.0, 0.26), "e0.82_a3": (0.82, 0.27), "e0.82_a0": (0.82, 0.23)}
    cols = {"EP2": "#555555", "e0.82_a3": "#0072B2", "e0.82_a0": "#E69F00"}
    for j, b in enumerate(BOOKS):
        y0 = 4.55 - j * 1.35
        ax.plot([0.35, 2.35], [y0, y0], color="#333333", lw=0.8)
        e, cc = levels[b]
        for x in (-e, -cc, cc, e):
            xx = 1.35 + x * 0.95
            ax.plot([xx, xx], [y0 - 0.16, y0 + 0.16], color=cols[b], lw=2.2)
        for x in (-1, 1):
            xx = 1.35 + x * 0.95
            ax.plot([xx, xx], [y0 - 0.08, y0 + 0.08], color="#999999", lw=0.6)
        ax.text(2.5, y0, BN[b], va="center", fontsize=9)
    ax.text(1.35, 5.25, "Candidate codebooks", ha="center", fontsize=9)
    ax.text(1.35, 0.35, "levels $\\{-e,-c,c,e\\}$", ha="center", fontsize=8)
    # pairing grid
    gx, gy, cw = 4.55, 1.35, 0.72
    for i, k in enumerate(BOOKS):
        for j, v in enumerate(BOOKS):
            x = gx + j * cw; y = gy + (2 - i) * cw
            ax.add_patch(Rectangle((x, y), cw * 0.92, cw * 0.92, facecolor="#EEF2F6", edgecolor="#666666", lw=0.6))
            ax.text(x + cw * 0.46, y + cw * 0.46, BN[k] + "/" + BN[v], ha="center", va="center", fontsize=7.2)
        ax.text(gx - 0.12, gy + (2 - i) * cw + cw * 0.46, BN[k], ha="right", va="center", fontsize=8)
    for j, v in enumerate(BOOKS):
        ax.text(gx + j * cw + cw * 0.46, gy + 3 * cw + 0.02, BN[v], ha="center", va="bottom", fontsize=8)
    ax.text(gx + 1.5 * cw, 5.25, "Nine K/V pairings", ha="center", fontsize=9)
    ax.text(gx - 0.95, gy + 1.5 * cw, "K", ha="center", va="center", fontsize=8, rotation=90)
    ax.text(gx + 1.5 * cw, gy - 0.3, "V", ha="center", va="center", fontsize=8)
    # calibration and selection boxes
    boxes = [
        (7.45, 2.55, 2.75, 1.55, "Held-out calibration\n" + r"$J=\frac{1}{2}\sum_{R\in\{0,128\}}\mathcal{L}(R)$" + "\n32 WikiText-2\ntraining sequences", "#FFF0D9"),
        (10.85, 2.55, 2.95, 1.55, "One fixed pairing\nper model\n" + r"$(Q_K^*,Q_V^*)$", "#DDF1E8"),
        (7.45, 0.35, 6.35, 1.25, "Inference: the same pairing is used in all layers,\non all datasets, and for both residual windows", "#DDF1E8"),
    ]
    for x, y, w, h, txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    facecolor=col, edgecolor="#444444", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.2)
    for x1, x2 in ((3.05, 4.0), (6.85, 7.4), (10.25, 10.8)):
        ax.annotate("", xy=(x2, 3.3), xytext=(x1, 3.3), arrowprops=dict(arrowstyle="->", lw=1, color="#333333"))
    ax.plot([12.3, 12.3], [2.5, 1.65], color="#333333", lw=1)
    ax.annotate("", xy=(12.3, 1.62), xytext=(12.3, 1.8), arrowprops=dict(arrowstyle="->", lw=1, color="#333333"))
    save(fig, "fig1_method")

    # Figure 2: calibration objective heatmaps (3x3)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
    for ax, m in zip(axes, MODELS):
        sc = res["selection"][m]["scores9"]
        base = sc[S9[m]]
        Z = np.array([[100 * (math.exp(sc[pname(k, v)] - base) - 1) for v in BOOKS] for k in BOOKS])
        im = ax.imshow(Z, cmap="Blues", vmin=0, vmax=max(30, Z.max()))
        for i in range(3):
            for j in range(3):
                ax.text(j, i, "%.1f" % Z[i, j], ha="center", va="center", fontsize=8,
                        color="white" if Z[i, j] > 0.6 * max(30, Z.max()) else "black")
        ki, vi = BOOKS.index(S9[m][2:].split("|V:")[0]), BOOKS.index(S9[m].split("|V:")[1])
        ax.add_patch(Rectangle((vi - 0.5, ki - 0.5), 1, 1, fill=False, edgecolor="#D55E00", lw=2.2))
        oi = S4[m]
        ki4, vi4 = BOOKS.index(oi[2:].split("|V:")[0]), BOOKS.index(oi.split("|V:")[1])
        if (ki4, vi4) != (ki, vi):
            ax.add_patch(Rectangle((vi4 - 0.5, ki4 - 0.5), 1, 1, fill=False, edgecolor="#009E73", lw=1.6, ls="--"))
        ax.set_xticks(range(3), [BN[b] for b in BOOKS]); ax.set_yticks(range(3), [BN[b] for b in BOOKS])
        ax.set_xlabel("Value codebook"); ax.set_title(MN[m])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("Key codebook")
    handles = [Rectangle((0, 0), 1, 1, fill=False, edgecolor="#D55E00", lw=2.2, label="Nine-candidate selection"),
               Rectangle((0, 0), 1, 1, fill=False, edgecolor="#009E73", lw=1.6, ls="--", label="Four-candidate selection (if different)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "fig2_calibration_grid")

    # Figure 3: test perplexity of all pairings relative to H/H
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), sharey=True)
    labels = ["Wiki\n" + r"$R{=}0$", "Wiki\n" + r"$R{=}128$", "C4\n" + r"$R{=}0$", "C4\n" + r"$R{=}128$"]
    pcol = dict(zip(P9, ["#4D4D4D", "#0072B2", "#56B4E9", "#009E73", "#D55E00", "#E69F00", "#CC79A7", "#882255", "#BBBB44"]))
    for ax, m in zip(axes, MODELS):
        cs = [c for c in cells if c["model"] == m]
        x = np.arange(4)
        w = 0.085
        for j, p in enumerate(P9):
            vals = [100 * (c["ppl"][p] / c["ppl"][P9[0]] - 1) for c in cs]
            ax.bar(x + (j - 4) * w, vals, width=w * 0.92, color=pcol[p], edgecolor="none")
            for kk, c in enumerate(cs):
                if c["selected"] == p:
                    ax.plot(x[kk] + (j - 4) * w, vals[kk] - 2.6, marker="v", color="black", markersize=3.2, clip_on=False)
        ax.axhline(0, color="#333333", lw=0.7)
        ax.set_xticks(x, labels, fontsize=6.8)
        ax.set_title(MN[m])
        ax.grid(axis="y", alpha=0.22, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("Perplexity change vs. H/H (%)")
    handles = [Rectangle((0, 0), 1, 1, color=pcol[p]) for p in P9] + [Line2D([], [], marker="v", color="black", ls="", markersize=4)]
    fig.legend(handles, ["K/V = " + short_tex(p) for p in P9] + ["selected"], loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save(fig, "fig3_test_pairings")

    # Figure 4: paired confidence intervals
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    y = np.arange(len(cells))
    style = [("original4", "vs. Sel.-4", "#CC79A7", "D"), ("AOE", "vs. AOE selection", "#E69F00", "P"),
             ("KIVI", "vs. KIVI", "#D55E00", "o"), ("EP2", "vs. H/H", "#555555", "s"), ("Soft82", "vs. S$_3$/S$_3$", "#009E73", "^")]
    for j, (key, lab, col, mk) in enumerate(style):
        yy = y + (j - 2) * 0.16
        vals = np.array([c["comparisons"][key]["relative_ppl_pct"] for c in cells])
        ci = np.array([c["comparisons"][key]["ci95_pct"] for c in cells])
        ax.errorbar(vals, yy, xerr=np.vstack([vals - ci[:, 0], ci[:, 1] - vals]), fmt=mk, color=col,
                    markersize=3.3, lw=0.9, capsize=1.6, label=lab)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(y, ["%s | %s | $R{=}%d$" % (MN[c["model"]], DN[c["dataset"]], c["R"]) for c in cells])
    ax.invert_yaxis()
    ax.set_xlabel("Perplexity change of the nine-candidate selection (%)")
    ax.grid(axis="x", alpha=0.22, lw=0.6)
    ax.legend(ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig4_confidence_intervals")

    # Figure 5: AOE vs calibration perplexity for the four original pairings
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
    S4short = {P4[0]: "H/H", P4[1]: r"H/S$_3$", P4[2]: r"S$_3$/H", P4[3]: r"S$_3$/S$_3$"}
    c4col = ["#555555", "#0072B2", "#E69F00", "#009E73"]
    for ax, m in zip(axes, MODELS):
        aoe = F["aoe"][m + "|wiki_train_ho"]["mean"]
        for j, p in enumerate(P4):
            xx = 100 * (math.exp(np.mean([row(m, p, R, "wiki_train_ho")["nll"] - row(m, P4[0], R, "wiki_train_ho")["nll"] for R in (0, 128)])) - 1)
            yy = 100 * (np.mean([aoe["KV:%s|R%d" % (p, R)] / aoe["KV:%s|R%d" % (P4[0], R)] for R in (0, 128)]) - 1)
            chosen_aoe = aoe_pair(m) == p
            ax.scatter(yy, xx, s=70 if p == S4[m] else 36, color=c4col[j], marker="*" if p == S4[m] else "o", zorder=3)
            if chosen_aoe:
                ax.scatter(yy, xx, s=170, facecolors="none", edgecolors="#D55E00", lw=1.2, zorder=2)
            ax.annotate(S4short[p], (yy, xx), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
        ax.axhline(0, color="#999999", lw=0.6, zorder=0); ax.axvline(0, color="#999999", lw=0.6, zorder=0)
        ax.margins(x=0.28, y=0.25)
        ax.set_title(MN[m]); ax.set_xlabel("AOE change vs. H/H (%)")
        ax.grid(alpha=0.2, lw=0.6)
    axes[0].set_ylabel("Calibration perplexity\nchange vs. H/H (%)")
    handles = [Line2D([], [], marker="*", color="#444444", ls="", markersize=8, label="Lowest calibration perplexity"),
               Line2D([], [], marker="o", color="white", markeredgecolor="#D55E00", markeredgewidth=1.2, ls="", markersize=9, label="Lowest AOE")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "fig5_aoe_vs_perplexity")

    # console summary
    print(json.dumps({m: dict(expanded=short(S9[m]), original=short(S4[m]),
                              alternatives={k: short(v) for k, v in res["selection"][m]["alternatives"].items()},
                              bootstrap={short(k): v for k, v in res["selection"][m]["bootstrap_frequency"].items() if v})
                      for m in MODELS}, indent=1))
    print("global", short(gpair))
    print(json.dumps(res["summary"], indent=1))
    print("matches oracle9", res["expanded_matches_oracle9"], "orig matches oracle4", res["original_matches_oracle4"],
          "regret mean %.3f max %.3f" % (res["selected_regret_mean_pct"], res["selected_regret_max_pct"]))
    for c in cells:
        print(c["model"], c["dataset"], c["R"], "sel", short(c["selected"]), "oracle", short(c["oracle9"]), "regret %.2f" % c["selected_regret_pct"],
              "AOE", short(c["comparisons"]["AOE"]["pair"]))

if __name__ == "__main__":
    main()
