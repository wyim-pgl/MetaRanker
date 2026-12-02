#!/usr/bin/env python3
"""MetaRanker figure: PCAWG grouped CV, feature weights, abstention curve, public ROS1 zero-shot.

Reads only the TSV files in ./input (copied from ../../results by `make figures`) and writes
fig_meta_ranker.{png,pdf,svg} next to this script.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import style as ns

HERE = Path(__file__).resolve().parent
INP = HERE / "input"

SHORT_ID = {
    "TCGA-64-1680": "TCGA-64-1680",
    "TCGA-86-8278": "TCGA-86-8278",
    "NSLC-0290-T01 / NSLC-HOKO-0115": "NSLC-0290",
    "MSK P-0024572-T01-IM6": "P-0024572",
    "MSK P-0040577-T01-IM6": "P-0040577",
    "GSE40419 S39 (GSM993681)": "GSE40419 S39",
}
LABEL_OFFSET = {
    "TCGA-64-1680": (-2, 16, "center"),
    "GSE40419 S39": (6, -12, "left"),
    "TCGA-86-8278": (-6, -14, "right"),
    "P-0024572": (6, 10, "left"),
    "P-0040577": (6, 8, "left"),
    "NSLC-0290": (6, 8, "left"),
}
REGION_COLOR = {"intron28": ns.NPG["salmon"], "intron32": ns.NPG["red"], "intron33": ns.NPG["navy"]}


def read_tsv(name):
    with open(INP / name, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def panel_cv(ax, cv):
    cv_m = {(r["scope"], r["system"]): r for r in cv}
    metrics = [
        ("case", "top1_acc", "Case\nTop-1\n(n=109)"),
        ("case", "top3_acc", "Case\nTop-3\n(n=109)"),
        ("control", "top1_acc", "Control\nTop-1\n(n=383)"),
        ("combined", "top1_acc", "Pooled\nTop-1\n(n=492)"),
    ]
    systems = [
        ("AG_polyA_1Mb_official", "AlphaGenome 1 Mb", ns.NPG["cyan"]),
        ("SA_top_annotated", "SpliceAI top annot.", ns.NPG["green"]),
        ("Unsup_3M_Mean", "3-model mean", ns.NEUTRAL),
        ("MetaRanker_Linear", "MetaRanker-Linear", ns.NPG["navy"]),
        ("MetaRanker_GBDT", "MetaRanker-GBDT", ns.NPG["red"]),
    ]
    x = np.arange(len(metrics))
    bw = 0.15
    for idx, (sy, lab, col) in enumerate(systems):
        ys = [100 * float(cv_m[(sc, sy)][fld]) for sc, fld, _ in metrics]
        ax.bar(x + (idx - 2.0) * bw, ys, width=bw, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in metrics], fontsize=6.0)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Accuracy / recall (%)")
    ax.set_title("PCAWG 5-fold grouped CV", fontsize=7.5, pad=4)
    ax.legend(loc="upper left", ncol=2, fontsize=6.0, columnspacing=0.6, handletextpad=0.3, borderpad=0.1)


def panel_weights(ax, fw):
    pretty = {
        "annot_order_inv": "1 / annotated exon order",
        "is_annotated": "Annotated exon",
        "ag_polya_rank_inv": "1 / AlphaGenome rank",
        "n_annot_upstream": "# annotated upstream",
        "sa_present": "In SpliceAI pool",
        "pa_present": "In Pangolin pool",
        "ag_polya_share_all": "AlphaGenome share (all)",
        "is_first_annot_downstream": "First downstream exon",
        "sa_delta_upstream": "SpliceAI - upstream max",
        "n_models_top_score": "# models top score",
    }
    top = fw[:10][::-1]
    y = np.arange(len(top))
    means = [float(r["cv_mean_weight"]) for r in top]
    sds = [float(r["cv_sd_weight"]) for r in top]
    cols = [ns.NPG["navy"] if v >= 0 else ns.NPG["red"] for v in means]
    ax.barh(y, means, xerr=sds, height=0.62, color=cols, error_kw={"lw": 0.7, "ecolor": ns.INK})
    ax.axvline(0, color=ns.INK, lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([pretty.get(r["feature"], r["feature"]) for r in top], fontsize=6.0)
    ax.set_xlabel("Standardized weight (mean ± SD, 5 folds)")
    ax.set_title("MetaRanker-Linear top-10 weights", fontsize=7.5, pad=4)


def panel_abstention(ax, ab, cv):
    for mod, scope, lab, col, fmt in [
        ("MetaRanker_Linear", "combined", "Linear, pooled", ns.NPG["navy"], "-o"),
        ("MetaRanker_GBDT", "combined", "GBDT, pooled", ns.NPG["red"], "-s"),
        ("MetaRanker_Linear", "case", "Linear, case", ns.NPG["green"], "--^"),
    ]:
        sub = [r for r in ab if r["model"] == mod and r["scope"] == scope and r["criterion"] == "top1_prob"]
        sub.sort(key=lambda r: float(r["target_coverage"]))
        ax.plot([100 * float(r["actual_coverage"]) for r in sub], [100 * float(r["top1_acc"]) for r in sub],
                fmt, color=col, lw=1.1, ms=3.2, label=lab)
    ag = 100 * float(next(r for r in cv if r["scope"] == "combined"
                          and r["system"] == "AG_polyA_1Mb_official")["top1_acc"])
    ax.axhline(ag, color=ns.NEUTRAL, ls=":", lw=0.8)
    ax.text(97, ag + 1.0, f"AlphaGenome 1 Mb, pooled ({ag:.1f}%)", fontsize=6.0, color=ns.NEUTRAL)
    ax.set_xlim(104, 46)
    ax.set_ylim(25, 102)
    ax.set_xlabel("Coverage (% called from DNA)")
    ax.set_ylabel("Top-1 accuracy on kept calls (%)")
    ax.set_title("Abstention by top-1 probability", fontsize=7.5, pad=4)
    ax.legend(loc="center right", fontsize=6.0, borderpad=0.1)


def panel_zeroshot_scatter(ax, zs):
    for r in zs:
        ex, py = float(r["meta_entropy_bits"]), float(r["meta_top1_prob"])
        ok = r["meta_top1_correct"] == "1"
        col = REGION_COLOR.get(r["ros1_region"], ns.NEUTRAL)
        ax.scatter([ex], [py], s=34, marker="o", facecolors=col if ok else "white", edgecolors=col,
                   linewidths=1.1, zorder=5)
        name = SHORT_ID.get(r["window_id"], r["window_id"])
        dx, dy, ha = LABEL_OFFSET.get(name, (5, 2, "left"))
        ax.annotate(f"{name}\n({r['meta_top1']}; obs {r['observed_acceptor']})", (ex, py), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.0, color=ns.INK, ha=ha, va="center")
    ax.axvline(1.0, color=ns.NEUTRAL, ls="--", lw=0.7)
    ax.axhline(0.75, color=ns.NEUTRAL, ls="--", lw=0.7)
    ax.text(1.05, 0.40, "defer_to_rna\n(p < 0.75 or H > 1 bit)", fontsize=6.0, color=ns.NEUTRAL)
    for reg, col in REGION_COLOR.items():
        ax.scatter([], [], s=24, color=col, label=reg)
    ax.scatter([], [], s=24, facecolors="white", edgecolors=ns.INK, label="top-1 wrong")
    ax.legend(loc="upper right", fontsize=6.0, borderpad=0.1, handletextpad=0.2)
    ax.set_xlim(0.5, 3.4)
    ax.set_ylim(0.35, 1.0)
    ax.set_xlabel("Entropy of candidate distribution (bits)")
    ax.set_ylabel("Top-1 probability")
    ax.set_title("Zero-shot, 6 public CD74-ROS1 cases", fontsize=7.5, pad=4)


def panel_zeroshot_bars(ax, summ):
    order = [
        ("MetaRanker_Linear", "MetaRanker-Linear", ns.NPG["navy"]),
        ("AlphaGenome_alone", "AlphaGenome alone", ns.NPG["cyan"]),
        ("SpliceAI_first_ge_0.5", "SpliceAI first ≥0.5", ns.NPG["green"]),
        ("Pangolin_first_ge_0.5", "Pangolin first ≥0.5", ns.NPG["lavender"]),
        ("Always_E34", "Always E34", ns.NEUTRAL),
        ("Next_inframe_exon_rule", "Next in-frame exon", ns.NPG["beige"]),
    ]
    by = {r["system"]: r for r in summ}
    y = np.arange(len(order))[::-1]
    for yi, (key, lab, col) in zip(y, order):
        r = by[key]
        k1 = int(r["top1_correct"])
        ax.barh(yi + 0.18, k1, height=0.34, color=col)
        ax.text(k1 + 0.08, yi + 0.18, f"Top-1 {k1}/6", va="center", fontsize=6.0)
        if r["top3_correct"] != "NA":
            k3 = int(r["top3_correct"])
            ax.barh(yi - 0.18, k3, height=0.34, color=col, alpha=0.45)
            ax.text(k3 + 0.08, yi - 0.18, f"Top-3 {k3}/6", va="center", fontsize=6.0)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab, _ in order], fontsize=6.0)
    ax.set_xlim(0, 8.2)
    ax.set_xticks(range(7))
    ax.set_xlabel("Cases with observed acceptor recovered (of 6)")
    ax.set_title("Zero-shot vs simple baselines", fontsize=7.5, pad=4)


def main():
    ns.apply()
    cv = read_tsv("cv_performance.tsv")
    fw = read_tsv("feature_weights.tsv")
    ab = read_tsv("calibration_abstention.tsv")
    zs = read_tsv("ros1_public_zeroshot.tsv")
    summ = read_tsv("ros1_public_zeroshot_summary.tsv")

    fig = plt.figure(figsize=ns.size("double", 150))
    boxes = [(0.065, 0.585, 0.235, 0.355), (0.475, 0.585, 0.195, 0.355), (0.765, 0.585, 0.22, 0.355),
             (0.065, 0.075, 0.38, 0.38), (0.64, 0.075, 0.345, 0.38)]
    axes = [fig.add_axes(b) for b in boxes]
    panel_cv(axes[0], cv)
    panel_weights(axes[1], fw)
    panel_abstention(axes[2], ab, cv)
    panel_zeroshot_scatter(axes[3], zs)
    panel_zeroshot_bars(axes[4], summ)
    for ax, letter, x in zip(axes, "ABCDE", (-0.2, -0.95, -0.25, -0.13, -0.5)):
        ns.panel_letter(ax, letter, x=x, y=1.04)
    ns.save(fig, HERE, "fig_meta_ranker")
    print("fig_meta_ranker written")


if __name__ == "__main__":
    main()
