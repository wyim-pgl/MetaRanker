#!/usr/bin/env python3
"""Build leak-free unified candidate-level dataset for PCAWG multi-model meta-ranking.

For every observed-evaluable PCAWG fusion (n=492: 109 cases, 383 controls), builds the
union of downstream acceptor candidates (pos0 >= 15001 in the 45,002 bp window) across:
  - GENCODE v19 annotated acceptors (spliceai_pcawg_site_scores.tsv, pangolin_pcawg_site_scores.tsv)
  - Top cryptic/unannotated acceptors (spliceai_pcawg_top_sites.tsv, pangolin_pcawg_top_sites.tsv)
  - AlphaGenome returned acceptors (donor_alternatives mapped by pos45 = pos1M - 334532)

All features are strictly computable from DNA + precomputed splicing model scores prior to
observing RNA. Outputs:
  - <out-candidates>  (default: data/pcawg_candidates.tsv.gz)
  - <out-summary>     (default: results/candidate_pool_summary.tsv)

The upstream tables are the PCAWG benchmark outputs (window metadata, SpliceAI/Pangolin site
scores, AlphaGenome lung junction predictions). A gzipped copy of exactly these tables ships
in data/pcawg_upstream/, so this script runs inside the repository; see README.md.

Usage: python3 -B build_candidates.py [--pcawg-dir DIR] [--out-candidates F] [--out-summary F]
"""
import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PCAWG = HERE / "data" / "pcawg_upstream"
RES_DIR = HERE / "results"

OFFSET_45K_TO_1M = 334532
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


def load_ag_donor_alternatives(pcawg_dir):
    """Return {construct_id: [rows]} from the combined lung donor_alternatives table."""
    by_cid = defaultdict(list)
    for r in read_tsv(Path(pcawg_dir) / "alphagenome" / "donor_alternatives_lung.tsv"):
        by_cid[r["construct_id"]].append(r)
    return by_cid


def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def connected_components_groups(wids, meta):
    """Assign each window to a connected component of (wgs_aliquot_id, fusion_id)
    so neither patient nor fusion gene pair crosses CV folds.
    """
    adj = defaultdict(set)
    for w in wids:
        m = meta[w]
        p_node = ("P", m["wgs_aliquot_id"])
        f_node = ("F", m["fusion_id"])
        adj[p_node].add(f_node)
        adj[f_node].add(p_node)

    comp_id = {}
    cid = 0
    for w in wids:
        p_node = ("P", meta[w]["wgs_aliquot_id"])
        if p_node in comp_id:
            continue
        cid += 1
        stack = [p_node]
        comp_id[p_node] = cid
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in comp_id:
                    comp_id[v] = cid
                    stack.append(v)
    return {w: f"comp_{comp_id[('P', meta[w]['wgs_aliquot_id'])]}" for w in wids}


def dense_ranks(score_by_pos):
    """Return 1-based rank (highest score = rank 1, ties broken by smaller pos0)."""
    ordered = sorted(score_by_pos.items(), key=lambda kv: (-kv[1], kv[0]))
    return {p: i + 1 for i, (p, _) in enumerate(ordered)}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pcawg-dir", type=Path, default=PCAWG, help="upstream PCAWG benchmark tables")
    ap.add_argument("--out-candidates", type=Path, default=HERE / "data" / "pcawg_candidates.tsv.gz")
    ap.add_argument("--out-summary", type=Path, default=RES_DIR / "candidate_pool_summary.tsv")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    PCAWG = args.pcawg_dir
    ag_rows_by_cid = load_ag_donor_alternatives(PCAWG)
    meta ={r["row_id"]: r for r in read_tsv(PCAWG / "pcawg_benchmark_candidates.with_sv5.tsv")}
    ct = {r["window_id"]: r for r in read_tsv(PCAWG / "alphagenome" / "construct_table.tsv")}
    sa_eval = {r["window_id"]: r for r in read_tsv(PCAWG / "results" / "spliceai_pcawg_eval_per_window.tsv")}
    pa_eval = {r["window_id"]: r for r in read_tsv(PCAWG / "results" / "pangolin_pcawg_eval_per_window.tsv")}

    obs_wids = sorted(w for w, r in ct.items() if r["observed_evaluable_old"] == "1")
    assert len(obs_wids) == 492

    # Load SpliceAI & Pangolin site tables
    sa_annot = defaultdict(dict)
    for r in read_tsv(PCAWG / "results" / "spliceai_pcawg_site_scores.tsv"):
        if r["site_type"] == "acceptor":
            pos = int(r["position_in_window0"])
            if JUNC_45K <= pos < WIN_45K_LEN:
                sa_annot[r["window_id"]][pos] = max(sa_annot[r["window_id"]].get(pos, 0.0), float(r["spliceai_score"]))

    sa_top = defaultdict(dict)
    for r in read_tsv(PCAWG / "results" / "spliceai_pcawg_top_sites.tsv"):
        if r["site_type"] == "acceptor":
            pos = int(r["position_in_window0"])
            if JUNC_45K <= pos < WIN_45K_LEN:
                sa_top[r["window_id"]][pos] = max(sa_top[r["window_id"]].get(pos, 0.0), float(r["spliceai_score"]))

    pa_annot = defaultdict(dict)
    pa_annot_usage = defaultdict(dict)
    for r in read_tsv(PCAWG / "results" / "pangolin_pcawg_site_scores.tsv"):
        if r["site_type"] == "acceptor":
            pos = int(r["position_in_window0"])
            if JUNC_45K <= pos < WIN_45K_LEN:
                pa_annot[r["window_id"]][pos] = max(pa_annot[r["window_id"]].get(pos, 0.0), float(r["pangolin_p_splice_max"]))
                pa_annot_usage[r["window_id"]][pos] = max(pa_annot_usage[r["window_id"]].get(pos, 0.0), float(r["pangolin_usage_max"]))

    pa_top = defaultdict(dict)
    pa_top_usage = defaultdict(dict)
    for r in read_tsv(PCAWG / "results" / "pangolin_pcawg_top_sites.tsv"):
        if r["candidate_site_type"] in ("acceptor", ""):
            pos = int(r["position_in_window0"])
            if JUNC_45K <= pos < WIN_45K_LEN:
                pa_top[r["window_id"]][pos] = max(pa_top[r["window_id"]].get(pos, 0.0), float(r["pangolin_p_splice_max"]))
                pa_top_usage[r["window_id"]][pos] = max(pa_top_usage[r["window_id"]].get(pos, 0.0), float(r["pangolin_usage_max"]))

    # Load AlphaGenome donor_alternatives
    ag_polya_down = defaultdict(dict)
    ag_total_down = defaultdict(dict)
    ag_polya_allsum = {}
    ag_total_allsum = {}
    track_polya = "UBERON:0002048_polyA plus RNA-seq-encode"
    track_total = "UBERON:0002048_total RNA-seq-encode"

    for wid in obs_wids:
        c = ct[wid]
        if c["donor_in_construct"] != "1":
            ag_polya_allsum[wid] = 0.0
            ag_total_allsum[wid] = 0.0
            continue
        sp = st = 0.0
        for r in ag_rows_by_cid.get(c["construct_id"], []):
            val = float(r["predicted_value"])
            pos45 = int(r["acceptor_boundary0"]) - OFFSET_45K_TO_1M
            if r["track_name"] == track_polya:
                sp += val
                if JUNC_45K <= pos45 < WIN_45K_LEN:
                    ag_polya_down[wid][pos45] = max(ag_polya_down[wid].get(pos45, 0.0), val)
            elif r["track_name"] == track_total:
                st += val
                if JUNC_45K <= pos45 < WIN_45K_LEN:
                    ag_total_down[wid][pos45] = max(ag_total_down[wid].get(pos45, 0.0), val)
        ag_polya_allsum[wid] = sp
        ag_total_allsum[wid] = st

    cv_groups = connected_components_groups(obs_wids, meta)

    cand_rows = []
    summary_rows = []
    for wid in obs_wids:
        m = meta[wid]
        c = ct[wid]
        obs_pos = int(sa_eval[wid]["observed_pos"])
        nxt_pos = None if sa_eval[wid]["next_exon_pos"] in ("NA", "") else int(sa_eval[wid]["next_exon_pos"])

        # Build merged model dicts for downstream candidates
        sa_all = dict(sa_annot[wid])
        for p, v in sa_top[wid].items():
            sa_all[p] = max(sa_all.get(p, 0.0), v)
        pa_all = dict(pa_annot[wid])
        for p, v in pa_top[wid].items():
            pa_all[p] = max(pa_all.get(p, 0.0), v)
        pa_u_all = dict(pa_annot_usage[wid])
        for p, v in pa_top_usage[wid].items():
            pa_u_all[p] = max(pa_u_all.get(p, 0.0), v)

        annot_positions = sorted(set(sa_annot[wid]) | set(pa_annot[wid]))
        annot_order = {p: idx + 1 for idx, p in enumerate(annot_positions)}

        pool = sorted(set(annot_positions) | set(sa_all) | set(pa_all) | set(ag_polya_down[wid]) | set(ag_total_down[wid]))
        assert obs_pos in pool, f"{wid}: observed_pos {obs_pos} missing from candidate pool"

        # Precompute per-model downstream summaries
        ag_p_dict = ag_polya_down[wid]
        ag_t_dict = ag_total_down[wid]
        ag_p_sum_all = ag_polya_allsum[wid]
        ag_t_sum_all = ag_total_allsum[wid]
        ag_p_sum_down = sum(ag_p_dict.values())
        ag_t_sum_down = sum(ag_t_dict.values())

        ag_p_ranks = dense_ranks(ag_p_dict)
        sa_ranks = dense_ranks(sa_all)
        pa_ranks = dense_ranks(pa_all)

        ag_p_shares_down = {p: (v / ag_p_sum_down if ag_p_sum_down > 0 else 0.0) for p, v in ag_p_dict.items()}
        max_ag_down_share = max(ag_p_shares_down.values()) if ag_p_shares_down else 0.0
        ag_top_pos = min((p for p, s in ag_p_shares_down.items() if s == max_ag_down_share), default=None) if max_ag_down_share > 0 else None

        # Primary SpliceAI / Pangolin rules (matched to eval_per_window)
        sa_first_pos = None if sa_eval[wid]["first_ge_0.5_pos"] in ("NA", "") else int(sa_eval[wid]["first_ge_0.5_pos"])
        sa_top_annot_pos = None if sa_eval[wid]["top_annotated_pos"] in ("NA", "") else int(sa_eval[wid]["top_annotated_pos"])
        sa_highest_pos = min((p for p, s in sa_all.items() if s == max(sa_all.values())), default=None) if sa_all else None

        pa_first_pos = None if pa_eval[wid]["first_any_ge_0.5_pos"] in ("NA", "") else int(pa_eval[wid]["first_any_ge_0.5_pos"])
        pa_top_annot_pos = None if pa_eval[wid]["top_annotated_pos"] in ("NA", "") else int(pa_eval[wid]["top_annotated_pos"])
        pa_highest_pos = min((p for p, s in pa_all.items() if s == max(pa_all.values())), default=None) if pa_all else None

        # Running upstream maxima (strictly upstream of pos0, >= JUNC_45K)
        running_sa_max = 0.0
        running_pa_max = 0.0
        running_pa_u_max = 0.0
        n_annot_seen = 0

        next_inframe_raw = m["next_inframe"]
        frame_known = 1 if next_inframe_raw in ("0", "1") else 0
        next_inframe_val = int(next_inframe_raw) if frame_known else 0

        for pos in pool:
            is_annot = 1 if pos in annot_order else 0
            a_ord = annot_order.get(pos, 0)
            is_first_annot = 1 if a_ord == 1 else 0
            annot_ord_inv = (1.0 / a_ord) if a_ord > 0 else 0.0

            ag_val = ag_p_dict.get(pos, 0.0)
            ag_share_all = (ag_val / ag_p_sum_all) if ag_p_sum_all > 0 else 0.0
            ag_share_down = ag_p_shares_down.get(pos, 0.0)
            ag_tot_share_all = (ag_t_dict.get(pos, 0.0) / ag_t_sum_all) if ag_t_sum_all > 0 else 0.0
            ag_tot_share_down = (ag_t_dict.get(pos, 0.0) / ag_t_sum_down) if ag_t_sum_down > 0 else 0.0
            ag_rk_inv = (1.0 / ag_p_ranks[pos]) if pos in ag_p_ranks else 0.0
            ag_is_top = 1 if (ag_top_pos is not None and pos == ag_top_pos) else 0

            sa_sc = sa_all.get(pos, 0.0)
            sa_pres = 1 if pos in sa_all else 0
            sa_rk_inv = (1.0 / sa_ranks[pos]) if pos in sa_ranks else 0.0
            sa_is_first = 1 if (sa_first_pos is not None and pos == sa_first_pos) else 0
            sa_is_top_a = 1 if (sa_top_annot_pos is not None and pos == sa_top_annot_pos) else 0

            pa_sc = pa_all.get(pos, 0.0)
            pa_u = pa_u_all.get(pos, 0.0)
            pa_pres = 1 if pos in pa_all else 0
            pa_rk_inv = (1.0 / pa_ranks[pos]) if pos in pa_ranks else 0.0
            pa_is_first = 1 if (pa_first_pos is not None and pos == pa_first_pos) else 0
            pa_is_top_a = 1 if (pa_top_annot_pos is not None and pos == pa_top_annot_pos) else 0

            scores_3m = [ag_share_down, sa_sc, pa_sc]
            mean_3m = sum(scores_3m) / 3.0
            max_3m = max(scores_3m)
            min_3m = min(scores_3m)
            var_3m = sum((x - mean_3m) ** 2 for x in scores_3m) / 3.0
            std_3m = math.sqrt(var_3m)

            n_top1 = ag_is_top + sa_is_first + pa_is_first
            n_top_score = (
                ag_is_top
                + (1 if (sa_highest_pos is not None and pos == sa_highest_pos) else 0)
                + (1 if (pa_highest_pos is not None and pos == pa_highest_pos) else 0)
            )
            n_strong = (1 if ag_share_down >= 0.10 else 0) + (1 if sa_sc >= 0.50 else 0) + (1 if pa_sc >= 0.50 else 0)

            dist = pos - JUNC_45K
            assert dist >= 0

            cand_rows.append({
                "window_id": wid,
                "cv_group": cv_groups[wid],
                "wgs_aliquot_id": m["wgs_aliquot_id"],
                "fusion_id": m["fusion_id"],
                "group": c["group"],
                "category": c["category"],
                "pos0": pos,
                "y": 1 if pos == obs_pos else 0,
                "is_next_exon": 1 if (nxt_pos is not None and pos == nxt_pos) else 0,
                # AlphaGenome features
                "ag_polya_val": f"{ag_val:.6f}",
                "ag_polya_log1p": f"{math.log1p(ag_val):.6f}",
                "ag_polya_share_all": f"{ag_share_all:.6f}",
                "ag_polya_share_down": f"{ag_share_down:.6f}",
                "ag_polya_rank_inv": f"{ag_rk_inv:.6f}",
                "ag_polya_is_top": ag_is_top,
                "ag_polya_margin_to_top": f"{ag_share_down - max_ag_down_share:.6f}",
                "ag_total_share_down": f"{ag_tot_share_down:.6f}",
                "ag_polya_minus_total": f"{ag_share_down - ag_tot_share_down:.6f}",
                "ag_donor_returned": 1 if ag_p_sum_down > 0 else 0,
                "ag_donor_total_log1p": f"{math.log1p(ag_p_sum_down):.6f}",
                # SpliceAI features
                "sa_score": f"{sa_sc:.6f}",
                "sa_present": sa_pres,
                "sa_rank_inv": f"{sa_rk_inv:.6f}",
                "sa_is_first_ge_05": sa_is_first,
                "sa_is_top_annot": sa_is_top_a,
                "sa_max_upstream": f"{running_sa_max:.6f}",
                "sa_delta_upstream": f"{sa_sc - running_sa_max:.6f}",
                # Pangolin features
                "pa_p_splice": f"{pa_sc:.6f}",
                "pa_usage": f"{pa_u:.6f}",
                "pa_present": pa_pres,
                "pa_rank_inv": f"{pa_rk_inv:.6f}",
                "pa_is_first_ge_05": pa_is_first,
                "pa_is_top_annot": pa_is_top_a,
                "pa_max_upstream": f"{running_pa_max:.6f}",
                "pa_delta_upstream": f"{pa_sc - running_pa_max:.6f}",
                # Consensus
                "n_models_top1": n_top1,
                "n_models_top_score": n_top_score,
                "n_models_strong": n_strong,
                "mean_score_3m": f"{mean_3m:.6f}",
                "max_score_3m": f"{max_3m:.6f}",
                "min_score_3m": f"{min_3m:.6f}",
                "std_score_3m": f"{std_3m:.6f}",
                # Geometry & DNA-known structure
                "dist_from_bkpt": dist,
                "log1p_dist_from_bkpt": f"{math.log1p(dist):.6f}",
                "is_annotated": is_annot,
                "is_first_annot_downstream": is_first_annot,
                "annot_order_inv": f"{annot_ord_inv:.6f}",
                "n_annot_upstream": n_annot_seen,
                "is_bkpt_lt_50bp": 1 if dist <= 50 else 0,
                "is_bkpt_lt_100bp": 1 if dist <= 100 else 0,
                # Leak-free DNA-only next-exon frame indicators (never uses obs_inframe!)
                "dna_frame_known": frame_known,
                "dna_next_exon_out_of_frame": 1 if (frame_known and is_first_annot and next_inframe_val == 0) else 0,
                "dna_next_exon_in_frame": 1 if (frame_known and is_first_annot and next_inframe_val == 1) else 0,
            })

            if sa_sc > running_sa_max:
                running_sa_max = sa_sc
            if pa_sc > running_pa_max:
                running_pa_max = pa_sc
            if pa_u > running_pa_u_max:
                running_pa_u_max = pa_u
            if is_annot:
                n_annot_seen += 1

        summary_rows.append({
            "window_id": wid,
            "cv_group": cv_groups[wid],
            "group": c["group"],
            "n_candidates": len(pool),
            "n_annot": len(annot_positions),
            "ag_returned": 1 if ag_p_sum_down > 0 else 0,
        })

    # Verify exact single positive per window
    pos_counts = defaultdict(int)
    for r in cand_rows:
        pos_counts[r["window_id"]] += r["y"]
    assert len(pos_counts) == 492 and all(v == 1 for v in pos_counts.values())

    write_tsv(args.out_candidates, cand_rows)
    write_tsv(args.out_summary, summary_rows)
    n_comp = len({r["cv_group"] for r in summary_rows})
    print(
        f"Built candidate pool: {len(cand_rows)} candidates across {len(summary_rows)} fusions "
        f"({n_comp} patient/fusion connected components)."
    )


if __name__ == "__main__":
    main()
