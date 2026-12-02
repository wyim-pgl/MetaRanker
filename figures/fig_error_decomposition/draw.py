#!/usr/bin/env python3
"""PCAWG fusion splicing error decomposition (4 panels).

Reads only the TSV files in ./input (copied from ../../results by `make figures`) and writes
fig_error_decomposition.{png,pdf,svg} next to this script.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import style as ns

HERE = Path(__file__).resolve().parent
INP = HERE / "input"


def read_tsv(name):
    with open(INP / name, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main():
    ns.apply()
    sv = read_tsv("sv_sensitivity.tsv")
    dist = read_tsv("retained_intron_distance.tsv")
    fr = read_tsv("frame_rescue_analysis.tsv")
    ora = read_tsv("topk_oracle_summary.tsv")

    fig, axes = plt.subplots(2, 2, figsize=ns.size("double", 128))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.93, bottom=0.10, wspace=0.28, hspace=0.40)

    # Panel A: AlphaGenome Control vs Case across SV orientation & donor-inclusion strata
    ax = axes[0, 0]
    ns.panel_letter(ax, "A", x=-0.14, y=1.05)
    strata = [
        ("all_evaluable", "All evaluable\n(109 / 383)"),
        ("compatible", "SV compatible\n(97 / 359)"),
        ("incompatible", "SV incompat.\n(12 / 24)"),
        ("donor_in_old_window", "Donor in 45kb\n(70 / 273)"),
    ]
    sv_idx = {(r["stratum"], r["group"], r["model"]): r for r in sv}
    x = np.arange(len(strata))
    w = 0.34
    ctrl_y = [100 * float(sv_idx[(s, "control", "AG_polyA_top_downstream")]["accuracy"]) for s, _ in strata]
    case_y = [100 * float(sv_idx[(s, "case", "AG_polyA_top_downstream")]["accuracy"]) for s, _ in strata]
    ax.bar(x - w / 2, ctrl_y, width=w, color=ns.NPG["navy"], label="Control (first exon)")
    ax.bar(x + w / 2, case_y, width=w, color=ns.NPG["red"], label="Case (skipped/cryptic)")
    for xi, cy, ky in zip(x, ctrl_y, case_y):
        ax.text(xi - w / 2, cy + 2, f"{cy:.1f}", ha="center", va="bottom", fontsize=6.0)
        ax.text(xi + w / 2, ky + 2, f"{ky:.1f}", ha="center", va="bottom", fontsize=6.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in strata], fontsize=6.2)
    ax.set_ylim(0, 126)
    ax.set_ylabel("AlphaGenome Top-1 accuracy (%)")
    ax.set_title("SV geometry & construct sensitivity", fontsize=7.5, pad=5)
    ax.legend(loc="upper center", ncol=2, fontsize=6.0, borderpad=0.2, columnspacing=0.8)

    # Panel B: Retained intron distance enrichment (later_exon_skip vs control)
    ax = axes[0, 1]
    ns.panel_letter(ax, "B", x=-0.14, y=1.05)
    enr = [r for r in dist if r["analysis_type"] == "enrichment_observed_evaluable"]
    thrs = ["bk_to_next<=50", "bk_to_next<=100", "bk_to_next<=200", "bk_to_next<=500"]
    tlabs = ["≤50 bp", "≤100 bp", "≤200 bp", "≤500 bp"]
    enr_m = {r["bin_or_threshold"]: r for r in enr}
    x = np.arange(len(thrs))
    sk_f = [100 * float(enr_m[t]["skip_frac"]) for t in thrs]
    ct_f = [100 * float(enr_m[t]["ctrl_frac"]) for t in thrs]
    ors = [float(enr_m[t]["odds_ratio"]) for t in thrs]
    ax.bar(x - w / 2, sk_f, width=w, color=ns.NPG["red"], label="Exon-skip cases (n=65)")
    ax.bar(x + w / 2, ct_f, width=w, color=ns.NPG["navy"], label="Controls (n=383)")
    for xi, sf, orv in zip(x, sk_f, ors):
        ax.text(xi - w / 2, sf + 1.0, f"OR={orv:.1f}×", ha="center", va="bottom", fontsize=6.0, color=ns.NPG["red"])
    ax.set_xticks(x)
    ax.set_xticklabels(tlabs, fontsize=6.5)
    ax.set_ylim(0, 38)
    ax.set_xlabel("Retained 3′ intron length (bk_to_next)")
    ax.set_ylabel("Fusions below threshold (%)")
    ax.set_title("Short-intron enrichment in skipping", fontsize=7.5, pad=5)
    ax.legend(loc="upper left", fontsize=6.0, borderpad=0.2)

    # Panel C: Frame-rescue error (sequence models erroneously picking out-of-frame next exon)
    ax = axes[1, 0]
    ns.panel_letter(ax, "C", x=-0.14, y=1.05)
    fr_m = {(r["stratum"], r["model"]): r for r in fr}
    mods = [
        ("AG_polyA_top_downstream", "AlphaGenome"),
        ("SA_first_ge_0.5", "SpliceAI (≥0.5)"),
        ("PA_first_any_ge_0.5", "Pangolin (≥0.5)"),
    ]
    x = np.arange(len(mods))
    obs_ok = [100 * float(fr_m[("case_frame_rescue_0_to_1", m)]["acc_obs"]) for m, _ in mods]
    err_nxt = [100 * float(fr_m[("case_frame_rescue_0_to_1", m)]["rate_next_exon"]) for m, _ in mods]
    ax.bar(x - w / 2, obs_ok, width=w, color=ns.NPG["green"], label="Correctly skips to in-frame")
    ax.bar(x + w / 2, err_nxt, width=w, color=ns.NPG["red"], label="Errs to out-of-frame next exon")
    for xi, oy, ey in zip(x, obs_ok, err_nxt):
        ax.text(xi - w / 2, oy + 2, f"{oy:.1f}", ha="center", va="bottom", fontsize=6.0)
        ax.text(xi + w / 2, ey + 2, f"{ey:.1f}", ha="center", va="bottom", fontsize=6.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in mods], fontsize=6.5)
    ax.set_ylim(0, 95)
    ax.set_ylabel("Share of frame-rescue cases (n=11, %)")
    ax.set_title("Failure on frame-rescue skipping (0→1)", fontsize=7.5, pad=5)
    ax.legend(loc="upper left", fontsize=6.0, borderpad=0.2)

    # Panel D: Top-1, Top-3 & 3-Model Union Oracle on Cases (n=109) vs Combined (n=492)
    ax = axes[1, 1]
    ns.panel_letter(ax, "D", x=-0.14, y=1.05)
    ora_m = {(r["group"], r["system"]): r for r in ora}
    sys_list = [
        ("AG_polyA", "AG Top-1/3"),
        ("SpliceAI_annot", "SA annot."),
        ("Pangolin_annot", "PA annot."),
        ("Oracle_Union_Top3", "3M Top-3\nOracle"),
        ("Oracle_Union_FullCandidatePool", "3M Pool\nOracle"),
    ]
    x = np.arange(len(sys_list))
    case_top1 = [100 * float(ora_m[("case", s)]["top1_acc"]) for s, _ in sys_list]
    case_top3 = [
        100 * float(ora_m[("case", s)]["top3_acc"]) if ora_m[("case", s)]["top3_acc"] != "NA" else 100 * float(ora_m[("case", s)]["top1_acc"])
        for s, _ in sys_list
    ]
    ax.bar(x[:3] - w / 2, case_top1[:3], width=w, color=ns.NPG["cyan"], label="Case Top-1")
    ax.bar(x[:3] + w / 2, case_top3[:3], width=w, color=ns.NPG["navy"], label="Case Top-3")
    ax.bar(x[3:], case_top3[3:], width=w * 1.4, color=ns.NPG["navy"])
    for xi, y1, y3 in zip(x, case_top1, case_top3):
        if xi < 3:
            ax.text(xi - w / 2, y1 + 2, f"{y1:.1f}", ha="center", va="bottom", fontsize=6.0)
            ax.text(xi + w / 2, y3 + 2, f"{y3:.1f}", ha="center", va="bottom", fontsize=6.0)
        else:
            ax.text(xi, y3 + 2, f"{y3:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in sys_list], fontsize=6.0)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Recall on skipped/cryptic cases (%)")
    ax.set_title("Multi-model complementarity (n=109)", fontsize=7.5, pad=5)
    ax.legend(loc="upper left", fontsize=6.0, borderpad=0.2)

    ns.save(fig, HERE, "fig_error_decomposition")
    print("fig_error_decomposition written")


if __name__ == "__main__":
    main()
