#!/usr/bin/env python3
"""Mechanistic error decomposition & SV/distance/frame sensitivity on PCAWG (hg19 / GENCODE v19).

Reads the frozen PCAWG benchmark metadata and precomputed outputs of AlphaGenome v2,
SpliceAI, and Pangolin (no API or GPU calls). Writes five TSV tables under results/:
  - sv_sensitivity.tsv
  - retained_intron_distance.tsv
  - frame_rescue_analysis.tsv
  - error_taxonomy.tsv
  - topk_oracle_summary.tsv

Inputs default to the gzipped PCAWG benchmark tables in data/pcawg_upstream/.

Usage: python3 -B error_decomposition.py [--pcawg-dir DIR] [--out-dir DIR]
"""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import beta, fisher_exact, mannwhitneyu

HERE = Path(__file__).resolve().parent
PCAWG = HERE / "data" / "pcawg_upstream"
RES_DIR = HERE / "results"

OFFSET_45K_TO_1M = 334532  # verified: 349533 (1 Mb junction0) - 15001 (45,002 bp junction0)
JUNC_45K = 15001
WIN_45K_LEN = 45002


def resolve(path):
    """Return path, or path + '.gz' when only the gzipped copy exists."""
    path = Path(path)
    if path.exists():
        return path
    gz = path.with_name(path.name + ".gz")
    if gz.exists():
        return gz
    raise FileNotFoundError(f"Missing input table: {path} (or {gz.name})")


def read_tsv(path):
    path = resolve(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cp_ci(k, n):
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def fmt_float(x, nd=4):
    if x is None or (isinstance(x, float) and x != x):
        return "NA"
    return f"{x:.{nd}f}"


def is_sv_compatible(row):
    """Sense 5'->3' chimeric transcription requires 5' breakend pointing toward 5' body
    (sv_strand5 == strand5) and 3' breakend pointing toward 3' body (sv_strand3 != strand3).
    """
    return (row["sv_strand5"] == row["strand5"]) and (row["sv_strand3"] != row["strand3"])


def load_all():
    meta = {r["row_id"]: r for r in read_tsv(PCAWG / "pcawg_benchmark_candidates.with_sv5.tsv")}
    win = {r["window_id"]: r for r in read_tsv(PCAWG / "pcawg_windows.tsv")}
    ct = {r["window_id"]: r for r in read_tsv(PCAWG / "alphagenome" / "construct_table.tsv")}

    ag_eval = defaultdict(dict)
    for r in read_tsv(PCAWG / "alphagenome" / "alphagenome_pcawg_eval_per_window.tsv"):
        ag_eval[r["track"]][r["window_id"]] = r

    sa_eval = {r["window_id"]: r for r in read_tsv(PCAWG / "results" / "spliceai_pcawg_eval_per_window.tsv")}
    pa_eval = {r["window_id"]: r for r in read_tsv(PCAWG / "results" / "pangolin_pcawg_eval_per_window.tsv")}

    # Load ranked acceptor lists per window for Top-K & Oracle analysis
    ag_ranked = {"polyA_plus": {}, "total": {}}
    track_map = {
        "UBERON:0002048_polyA plus RNA-seq-encode": "polyA_plus",
        "UBERON:0002048_total RNA-seq-encode": "total",
    }
    ag_rows_by_cid = defaultdict(list)
    for r in read_tsv(PCAWG / "alphagenome" / "donor_alternatives_lung.tsv"):
        ag_rows_by_cid[r["construct_id"]].append(r)
    for wid, c in ct.items():
        if c["donor_in_construct"] != "1":
            continue
        by_t = defaultdict(dict)
        for r in ag_rows_by_cid.get(c["construct_id"], []):
            tshort = track_map.get(r["track_name"])
            if not tshort:
                continue
            pos45 = int(r["acceptor_boundary0"]) - OFFSET_45K_TO_1M
            if pos45 >= JUNC_45K:
                val = float(r["predicted_value"])
                # keep max if duplicate (none expected)
                if pos45 not in by_t[tshort] or val > by_t[tshort][pos45]:
                    by_t[tshort][pos45] = val
        for tshort in ("polyA_plus", "total"):
            ag_ranked[tshort][wid] = [pos for pos, _ in sorted(by_t[tshort].items(), key=lambda kv: (-kv[1], kv[0]))]

    # SpliceAI & Pangolin downstream annotated and top_sites
    sa_annot = defaultdict(dict)
    for r in read_tsv(PCAWG / "results" / "spliceai_pcawg_site_scores.tsv"):
        if r["site_type"] == "acceptor":
            pos = int(r["position_in_window0"])
            if pos >= JUNC_45K:
                sa_annot[r["window_id"]][pos] = max(sa_annot[r["window_id"]].get(pos, -1.0), float(r["spliceai_score"]))

    sa_top = defaultdict(dict)
    for r in read_tsv(PCAWG / "results" / "spliceai_pcawg_top_sites.tsv"):
        if r["site_type"] == "acceptor":
            pos = int(r["position_in_window0"])
            if pos >= JUNC_45K:
                sa_top[r["window_id"]][pos] = max(sa_top[r["window_id"]].get(pos, -1.0), float(r["spliceai_score"]))

    pa_annot = defaultdict(dict)
    for r in read_tsv(PCAWG / "results" / "pangolin_pcawg_site_scores.tsv"):
        if r["site_type"] == "acceptor":
            pos = int(r["position_in_window0"])
            if pos >= JUNC_45K:
                pa_annot[r["window_id"]][pos] = max(pa_annot[r["window_id"]].get(pos, -1.0), float(r["pangolin_p_splice_max"]))

    pa_top = defaultdict(dict)
    for r in read_tsv(PCAWG / "results" / "pangolin_pcawg_top_sites.tsv"):
        if r["candidate_site_type"] in ("acceptor", ""):
            pos = int(r["position_in_window0"])
            if pos >= JUNC_45K:
                pa_top[r["window_id"]][pos] = max(pa_top[r["window_id"]].get(pos, -1.0), float(r["pangolin_p_splice_max"]))

    return {
        "meta": meta,
        "win": win,
        "ct": ct,
        "ag_eval": ag_eval,
        "sa_eval": sa_eval,
        "pa_eval": pa_eval,
        "ag_ranked": ag_ranked,
        "sa_annot": sa_annot,
        "sa_top": sa_top,
        "pa_annot": pa_annot,
        "pa_top": pa_top,
    }


def get_top1_pred(data, wid, model_key):
    """Return 45k-window pos0 (int) or None if no prediction."""
    if model_key == "AG_polyA_top_downstream":
        v = data["ag_eval"]["polyA_plus"][wid]["top_downstream_acceptor0"]
        return None if v in ("NA", "") else int(v) - OFFSET_45K_TO_1M
    if model_key == "AG_total_top_downstream":
        v = data["ag_eval"]["total"][wid]["top_downstream_acceptor0"]
        return None if v in ("NA", "") else int(v) - OFFSET_45K_TO_1M
    if model_key == "SA_first_ge_0.5":
        v = data["sa_eval"][wid]["first_ge_0.5_pos"]
        return None if v in ("NA", "") else int(v)
    if model_key == "SA_top_annotated":
        v = data["sa_eval"][wid]["top_annotated_pos"]
        return None if v in ("NA", "") else int(v)
    if model_key == "PA_first_any_ge_0.5":
        v = data["pa_eval"][wid]["first_any_ge_0.5_pos"]
        return None if v in ("NA", "") else int(v)
    if model_key == "PA_top_annotated":
        v = data["pa_eval"][wid]["top_annotated_pos"]
        return None if v in ("NA", "") else int(v)
    raise ValueError(model_key)


MODELS = [
    "AG_polyA_top_downstream",
    "AG_total_top_downstream",
    "SA_first_ge_0.5",
    "SA_top_annotated",
    "PA_first_any_ge_0.5",
    "PA_top_annotated",
]


def run_sv_sensitivity(data, obs_wids):
    rows = []
    strata = [
        ("overall", "all_evaluable", lambda w: True),
        ("fusion_class", "direct", lambda w: data["meta"][w]["fusion_class"] == "direct"),
        ("fusion_class", "composite", lambda w: data["meta"][w]["fusion_class"] == "composite"),
        ("sv_orientation", "compatible", lambda w: is_sv_compatible(data["meta"][w])),
        ("sv_orientation", "incompatible", lambda w: not is_sv_compatible(data["meta"][w])),
        ("combined_sv", "direct_and_compatible", lambda w: data["meta"][w]["fusion_class"] == "direct" and is_sv_compatible(data["meta"][w])),
        ("combined_sv", "composite_or_incompatible", lambda w: not (data["meta"][w]["fusion_class"] == "direct" and is_sv_compatible(data["meta"][w]))),
        ("window_inclusion", "donor_in_old_window", lambda w: data["win"][w]["donor_in_window"] == "1"),
        ("window_inclusion", "donor_in_1Mb_construct", lambda w: data["ct"][w]["donor_in_construct"] == "1"),
        ("window_inclusion", "N_count_zero", lambda w: int(data["ct"][w]["N_count"]) == 0),
        ("window_inclusion", "clean_direct_compat_donor45k_noN", lambda w: (
            data["meta"][w]["fusion_class"] == "direct"
            and is_sv_compatible(data["meta"][w])
            and data["win"][w]["donor_in_window"] == "1"
            and int(data["ct"][w]["N_count"]) == 0
        )),
    ]
    for svcls in ("DEL", "DUP", "TRA", "h2hINV", "t2tINV"):
        strata.append(("svclass", svcls, lambda w, s=svcls: data["meta"][w]["svclass"] == s))
    for cat in ("case:later_exon_skip", "case:other_annotated", "case:cryptic", "control:first_downstream"):
        strata.append(("category", cat, lambda w, c=cat: data["ct"][w]["category"] == c))

    for axis, stratum, pred_fn in strata:
        for grp in ("case", "control", "combined"):
            sub = [w for w in obs_wids if pred_fn(w) and (grp == "combined" or data["ct"][w]["group"] == grp)]
            if not sub:
                continue
            for m in MODELS:
                k = 0
                for w in sub:
                    obs_pos = int(data["sa_eval"][w]["observed_pos"])
                    p = get_top1_pred(data, w, m)
                    if p is not None and p == obs_pos:
                        k += 1
                n = len(sub)
                lo, hi = cp_ci(k, n)
                rows.append({
                    "axis": axis,
                    "stratum": stratum,
                    "group": grp,
                    "model": m,
                    "n_evaluable": n,
                    "n_correct": k,
                    "accuracy": fmt_float(k / n),
                    "ci95_lo": fmt_float(lo),
                    "ci95_hi": fmt_float(hi),
                })
    write_tsv(RES_DIR / "sv_sensitivity.tsv", rows)


def run_distance_analysis(data, obs_wids):
    rows = []
    # Distribution comparison: later_exon_skip vs control (both all 612-set and obs_evaluable)
    for scope_name, wids in [("all_selected", list(data["meta"])), ("observed_evaluable", obs_wids)]:
        skip_d = [int(data["meta"][w]["bk_to_next"]) for w in wids if data["ct"][w]["category"] == "case:later_exon_skip"]
        ctrl_d = [int(data["meta"][w]["bk_to_next"]) for w in wids if data["ct"][w]["group"] == "control"]
        u_stat, mw_p = mannwhitneyu(skip_d, ctrl_d, alternative="two-sided")
        for thr in (50, 100, 200, 500):
            sk_le = sum(x <= thr for x in skip_d)
            ct_le = sum(x <= thr for x in ctrl_d)
            or_val, f_p = fisher_exact([[sk_le, len(skip_d) - sk_le], [ct_le, len(ctrl_d) - ct_le]])
            rows.append({
                "analysis_type": f"enrichment_{scope_name}",
                "group": "later_exon_skip_vs_control",
                "bin_or_threshold": f"bk_to_next<={thr}",
                "model": "NA",
                "n_skip": len(skip_d),
                "n_skip_le": sk_le,
                "skip_frac": fmt_float(sk_le / len(skip_d)),
                "n_ctrl": len(ctrl_d),
                "n_ctrl_le": ct_le,
                "ctrl_frac": fmt_float(ct_le / len(ctrl_d)),
                "odds_ratio": fmt_float(or_val),
                "fisher_p": f"{f_p:.4g}",
                "mannwhitney_p": f"{mw_p:.4g}",
                "n_correct": "NA",
                "accuracy": "NA",
                "ci95_lo": "NA",
                "ci95_hi": "NA",
            })

    bins = [
        ("<=50", lambda d: d <= 50),
        ("51-100", lambda d: 50 < d <= 100),
        ("101-500", lambda d: 100 < d <= 500),
        ("501-2000", lambda d: 500 < d <= 2000),
        (">2000", lambda d: d > 2000),
    ]
    for grp in ("case:later_exon_skip", "case", "control"):
        for bname, bfn in bins:
            sub = [
                w for w in obs_wids
                if bfn(int(data["meta"][w]["bk_to_next"]))
                and (data["ct"][w]["category"] == grp if ":" in grp else data["ct"][w]["group"] == grp)
            ]
            if not sub:
                continue
            for m in MODELS:
                k = sum(
                    get_top1_pred(data, w, m) == int(data["sa_eval"][w]["observed_pos"])
                    for w in sub
                )
                n = len(sub)
                lo, hi = cp_ci(k, n)
                rows.append({
                    "analysis_type": "binned_accuracy",
                    "group": grp,
                    "bin_or_threshold": bname,
                    "model": m,
                    "n_skip": "NA",
                    "n_skip_le": "NA",
                    "skip_frac": "NA",
                    "n_ctrl": "NA",
                    "n_ctrl_le": "NA",
                    "ctrl_frac": "NA",
                    "odds_ratio": "NA",
                    "fisher_p": "NA",
                    "mannwhitney_p": "NA",
                    "n_correct": k,
                    "accuracy": fmt_float(k / n),
                    "ci95_lo": fmt_float(lo),
                    "ci95_hi": fmt_float(hi),
                })
    write_tsv(RES_DIR / "retained_intron_distance.tsv", rows)


def run_frame_rescue(data, obs_wids):
    rows = []
    strata = [
        ("case_frame_rescue_0_to_1", lambda r: r["set"] == "case" and r["next_inframe"] == "0" and r["obs_inframe"] == "1"),
        ("case_0_to_0", lambda r: r["set"] == "case" and r["next_inframe"] == "0" and r["obs_inframe"] == "0"),
        ("case_1_to_1", lambda r: r["set"] == "case" and r["next_inframe"] == "1" and r["obs_inframe"] == "1"),
        ("case_1_to_0", lambda r: r["set"] == "case" and r["next_inframe"] == "1" and r["obs_inframe"] == "0"),
        ("case_next_oof_obs_known", lambda r: r["set"] == "case" and r["next_inframe"] == "0" and r["obs_inframe"] in ("0", "1")),
        ("case_next_inf_obs_known", lambda r: r["set"] == "case" and r["next_inframe"] == "1" and r["obs_inframe"] in ("0", "1")),
        ("control_1_to_1", lambda r: r["set"] == "control" and r["next_inframe"] == "1" and r["obs_inframe"] == "1"),
        ("control_0_to_0", lambda r: r["set"] == "control" and r["next_inframe"] == "0" and r["obs_inframe"] == "0"),
    ]
    for sname, sfn in strata:
        sub = [w for w in obs_wids if sfn(data["meta"][w])]
        if not sub:
            continue
        for m in MODELS:
            k_obs = 0
            k_nxt = 0
            k_nopred = 0
            for w in sub:
                obs_pos = int(data["sa_eval"][w]["observed_pos"])
                nxt_pos = None if data["sa_eval"][w]["next_exon_pos"] in ("NA", "") else int(data["sa_eval"][w]["next_exon_pos"])
                p = get_top1_pred(data, w, m)
                if p is None:
                    k_nopred += 1
                elif p == obs_pos:
                    k_obs += 1
                elif nxt_pos is not None and p == nxt_pos:
                    k_nxt += 1
            n = len(sub)
            lo, hi = cp_ci(k_obs, n)
            lo_n, hi_n = cp_ci(k_nxt, n)
            rows.append({
                "stratum": sname,
                "model": m,
                "n_evaluable": n,
                "n_correct_obs": k_obs,
                "acc_obs": fmt_float(k_obs / n),
                "acc_obs_ci95_lo": fmt_float(lo),
                "acc_obs_ci95_hi": fmt_float(hi),
                "n_err_next_exon": k_nxt,
                "rate_next_exon": fmt_float(k_nxt / n),
                "rate_next_ci95_lo": fmt_float(lo_n),
                "rate_next_ci95_hi": fmt_float(hi_n),
                "n_no_pred": k_nopred,
            })
    write_tsv(RES_DIR / "frame_rescue_analysis.tsv", rows)


def run_error_taxonomy(data, obs_wids):
    rows = []
    cats = [
        "correct",
        "window_or_donor_missing",
        "no_signal_returned",
        "err_next_exon_frame_rescue",
        "err_next_exon_other",
        "err_other_acceptor",
    ]
    for grp in ("case", "control"):
        sub = [w for w in obs_wids if data["ct"][w]["group"] == grp]
        n = len(sub)
        for m in MODELS:
            counts = Counter()
            for w in sub:
                obs_pos = int(data["sa_eval"][w]["observed_pos"])
                nxt_pos = None if data["sa_eval"][w]["next_exon_pos"] in ("NA", "") else int(data["sa_eval"][w]["next_exon_pos"])
                p = get_top1_pred(data, w, m)
                if m.startswith("AG_"):
                    track = "polyA_plus" if "polyA" in m else "total"
                    st = data["ag_eval"][track][w]["status"]
                    if st == "not_sent_donor_outside_construct":
                        counts["window_or_donor_missing"] += 1
                        continue
                    if p is None:
                        counts["no_signal_returned"] += 1
                        continue
                else:
                    if p is None:
                        counts["no_signal_returned"] += 1
                        continue
                if p == obs_pos:
                    counts["correct"] += 1
                elif nxt_pos is not None and p == nxt_pos:
                    mr = data["meta"][w]
                    if mr["next_inframe"] == "0" and mr["obs_inframe"] == "1":
                        counts["err_next_exon_frame_rescue"] += 1
                    else:
                        counts["err_next_exon_other"] += 1
                else:
                    counts["err_other_acceptor"] += 1
            assert sum(counts.values()) == n, (grp, m, counts)
            for c in cats:
                k = counts[c]
                lo, hi = cp_ci(k, n)
                rows.append({
                    "group": grp,
                    "model": m,
                    "error_category": c,
                    "count": k,
                    "n_evaluable": n,
                    "fraction": fmt_float(k / n),
                    "ci95_lo": fmt_float(lo),
                    "ci95_hi": fmt_float(hi),
                })
    write_tsv(RES_DIR / "error_taxonomy.tsv", rows)


def rank_list_for_window(data, wid, spec):
    """Return ordered list of unique 45k-window pos0 candidates for Top-K / MRR / Oracle."""
    if spec == "AG_polyA":
        return data["ag_ranked"]["polyA_plus"].get(wid, [])
    if spec == "AG_total":
        return data["ag_ranked"]["total"].get(wid, [])
    if spec == "SpliceAI_annot":
        d = data["sa_annot"].get(wid, {})
        return [p for p, _ in sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))]
    if spec == "SpliceAI_all_pool":
        d = dict(data["sa_annot"].get(wid, {}))
        for p, v in data["sa_top"].get(wid, {}).items():
            d[p] = max(d.get(p, -1.0), v)
        return [p for p, _ in sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))]
    if spec == "Pangolin_annot":
        d = data["pa_annot"].get(wid, {})
        return [p for p, _ in sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))]
    if spec == "Pangolin_all_pool":
        d = dict(data["pa_annot"].get(wid, {}))
        for p, v in data["pa_top"].get(wid, {}).items():
            d[p] = max(d.get(p, -1.0), v)
        return [p for p, _ in sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))]
    raise ValueError(spec)


def run_topk_oracle(data, obs_wids):
    rows = []
    specs = ["AG_polyA", "AG_total", "SpliceAI_annot", "SpliceAI_all_pool", "Pangolin_annot", "Pangolin_all_pool"]
    for grp in ("case", "control", "combined"):
        sub = [w for w in obs_wids if grp == "combined" or data["ct"][w]["group"] == grp]
        n = len(sub)
        for sp in specs:
            top1 = top2 = top3 = in_pool = 0
            rr_sum = 0.0
            for w in sub:
                obs_pos = int(data["sa_eval"][w]["observed_pos"])
                rl = rank_list_for_window(data, w, sp)
                if obs_pos in rl:
                    in_pool += 1
                    rk = rl.index(obs_pos) + 1
                    rr_sum += 1.0 / rk
                    if rk <= 1:
                        top1 += 1
                    if rk <= 2:
                        top2 += 1
                    if rk <= 3:
                        top3 += 1
            rows.append({
                "group": grp,
                "system": sp,
                "n_evaluable": n,
                "top1_n": top1,
                "top1_acc": fmt_float(top1 / n),
                "top2_n": top2,
                "top2_acc": fmt_float(top2 / n),
                "top3_n": top3,
                "top3_acc": fmt_float(top3 / n),
                "in_pool_n": in_pool,
                "in_pool_oracle": fmt_float(in_pool / n),
                "mrr": fmt_float(rr_sum / n),
            })

        # Multi-model unions (Oracle across AG_polyA + SpliceAI + Pangolin)
        # 1) Union of primary Top-1 calls
        # 2) Union of Top-3 lists (AG_polyA, SpliceAI_all_pool, Pangolin_all_pool)
        # 3) Union of full candidate pools (AG_polyA + SpliceAI_all_pool + Pangolin_all_pool)
        u_top1 = u_top3 = u_pool = 0
        u_prim_top1 = 0
        for w in sub:
            obs_pos = int(data["sa_eval"][w]["observed_pos"])
            p_ag = get_top1_pred(data, w, "AG_polyA_top_downstream")
            p_sa = get_top1_pred(data, w, "SA_first_ge_0.5")
            p_pa = get_top1_pred(data, w, "PA_first_any_ge_0.5")
            if obs_pos in {p for p in (p_ag, p_sa, p_pa) if p is not None}:
                u_prim_top1 += 1
            r_ag = rank_list_for_window(data, w, "AG_polyA")
            r_sa = rank_list_for_window(data, w, "SpliceAI_all_pool")
            r_pa = rank_list_for_window(data, w, "Pangolin_all_pool")
            if obs_pos in set(r_ag[:1] + r_sa[:1] + r_pa[:1]):
                u_top1 += 1
            if obs_pos in set(r_ag[:3] + r_sa[:3] + r_pa[:3]):
                u_top3 += 1
            if obs_pos in (set(r_ag) | set(r_sa) | set(r_pa)):
                u_pool += 1
        for uname, k in [
            ("Oracle_Union_PrimaryTop1", u_prim_top1),
            ("Oracle_Union_MaxTop1", u_top1),
            ("Oracle_Union_Top3", u_top3),
            ("Oracle_Union_FullCandidatePool", u_pool),
        ]:
            rows.append({
                "group": grp,
                "system": uname,
                "n_evaluable": n,
                "top1_n": k,
                "top1_acc": fmt_float(k / n),
                "top2_n": "NA",
                "top2_acc": "NA",
                "top3_n": "NA",
                "top3_acc": "NA",
                "in_pool_n": k,
                "in_pool_oracle": fmt_float(k / n),
                "mrr": "NA",
            })
    write_tsv(RES_DIR / "topk_oracle_summary.tsv", rows)


def main(argv=None):
    global PCAWG, RES_DIR
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pcawg-dir", type=Path, default=PCAWG, help="upstream PCAWG benchmark tables")
    ap.add_argument("--out-dir", type=Path, default=RES_DIR, help="where the five TSV tables are written")
    args = ap.parse_args(argv)
    PCAWG, RES_DIR = args.pcawg_dir, args.out_dir
    data = load_all()
    obs_wids = sorted(w for w, r in data["ct"].items() if r["observed_evaluable_old"] == "1")
    assert len(obs_wids) == 492
    assert sum(data["ct"][w]["group"] == "case" for w in obs_wids) == 109
    assert sum(data["ct"][w]["group"] == "control" for w in obs_wids) == 383
    run_sv_sensitivity(data, obs_wids)
    run_distance_analysis(data, obs_wids)
    run_frame_rescue(data, obs_wids)
    run_error_taxonomy(data, obs_wids)
    run_topk_oracle(data, obs_wids)
    print("Error decomposition complete: 492 evaluable windows (109 case, 383 control).")


if __name__ == "__main__":
    main()
