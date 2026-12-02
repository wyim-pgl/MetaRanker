#!/usr/bin/env python3
"""Zero-shot application of the PCAWG-trained MetaRanker-Linear to six public CD74-ROS1 cases.

The model (results/final_linear_model.json) is trained only on 492 PCAWG hg19 windows; no
ROS1 data are used for training or tuning. Each public case is an hg38 60 kb construct with
the DNA breakpoint at position 30,000; candidates are downstream acceptors (pos0 >= 30,000).

Inputs (inside the repository):
  - data/ros1_public_candidates.tsv  per-candidate 39 features (same definitions as PCAWG)
  - data/ros1_public_cases.tsv       per-case observed RNA acceptor and single-model calls

Outputs under results/ (or --out-dir):
  - ros1_public_zeroshot.tsv          per-case MetaRanker call, probability, entropy, defer flag
  - ros1_public_zeroshot_summary.tsv  Top-1 / Top-3 of MetaRanker against simple baselines

Usage: python3 -B zeroshot_ros1.py [--candidates F] [--cases F] [--model F] [--out-dir DIR]
"""
import argparse
from collections import defaultdict
from pathlib import Path

import score_candidates as sc

HERE = Path(__file__).resolve().parent


def ag_ranked_labels(cands):
    """AlphaGenome-alone ranking: candidates with a positive lung polyA+ share, highest first."""
    scored = [(float(r["ag_polya_share_down"]), int(r["pos0"]), r["candidate_label"]) for r in cands]
    scored = [s for s in scored if s[0] > 0]
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [lab for _, _, lab in scored]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", type=Path, default=HERE / "data" / "ros1_public_candidates.tsv")
    ap.add_argument("--cases", type=Path, default=HERE / "data" / "ros1_public_cases.tsv")
    ap.add_argument("--model", type=Path, default=sc.DEFAULT_MODEL)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = ap.parse_args(argv)

    model = sc.load_model(args.model)
    cand_rows = sc.read_tsv(args.candidates)
    cases = sc.read_tsv(args.cases)
    windows, _ = sc.score_table(model, cand_rows)
    by_wid = {w["window_id"]: w for w in windows}
    cands_by_wid = defaultdict(list)
    for r in cand_rows:
        cands_by_wid[r["window_id"]].append(r)

    per_case = []
    # system -> list of (top1_correct, top3_correct or None)
    tallies = defaultdict(list)
    for case in cases:
        wid = case["window_id"]
        w = by_wid[wid]
        obs = case["observed_acceptor"]
        top3 = [x.rsplit(":", 1)[0] for x in w["meta_top3"].split(";")]
        ag_rank = ag_ranked_labels(cands_by_wid[wid])
        meta_ok = int(w["meta_top1"] == obs)
        meta_top3_ok = int(obs in top3)
        per_case.append({
            "window_id": wid,
            "source": case["source"],
            "ros1_region": case["ros1_region"],
            "observed_acceptor": obs,
            "n_candidates": w["n_candidates"],
            "meta_top1": w["meta_top1"],
            "meta_top1_prob": w["meta_top1_prob"],
            "meta_entropy_bits": w["meta_entropy_bits"],
            "defer_to_rna": w["defer_to_rna"],
            "meta_top3": w["meta_top3"],
            "meta_top1_correct": meta_ok,
            "meta_top3_correct": meta_top3_ok,
            "alphagenome_top": case["alphagenome_top"],
            "spliceai_first_ge_0.5": case["spliceai_first_ge_0.5"],
            "pangolin_first_ge_0.5": case["pangolin_first_ge_0.5"],
            "rule_next_exon": case["rule_next_exon"],
            "rule_next_inframe_exon": case["rule_next_inframe_exon"],
        })
        tallies["MetaRanker_Linear"].append((meta_ok, meta_top3_ok))
        tallies["AlphaGenome_alone"].append((int(case["alphagenome_top"] == obs), int(obs in ag_rank[:3])))
        tallies["SpliceAI_first_ge_0.5"].append((int(case["spliceai_first_ge_0.5"] == obs), None))
        tallies["Pangolin_first_ge_0.5"].append((int(case["pangolin_first_ge_0.5"] == obs), None))
        tallies["Always_E34"].append((int(obs == "E34"), None))
        tallies["Next_exon_rule"].append((int(case["rule_next_exon"] == obs), None))
        tallies["Next_inframe_exon_rule"].append((int(case["rule_next_inframe_exon"] == obs), None))

    summary = []
    n = len(cases)
    for system, vals in tallies.items():
        k1 = sum(v[0] for v in vals)
        has3 = vals[0][1] is not None
        k3 = sum(v[1] for v in vals) if has3 else None
        summary.append({
            "system": system,
            "n_cases": n,
            "top1_correct": k1,
            "top1_acc": f"{k1 / n:.4f}",
            "top3_correct": "NA" if k3 is None else k3,
            "top3_acc": "NA" if k3 is None else f"{k3 / n:.4f}",
        })
    n_defer = sum(int(r["defer_to_rna"]) for r in per_case)
    i32 = [r for r in per_case if r["ros1_region"] == "intron32"]
    summary.append({
        "system": "MetaRanker_defer_to_rna",
        "n_cases": n,
        "top1_correct": f"deferred={n_defer}",
        "top1_acc": f"{n_defer / n:.4f}",
        "top3_correct": f"intron32_deferred={sum(int(r['defer_to_rna']) for r in i32)}/{len(i32)}",
        "top3_acc": "NA",
    })

    sc.write_tsv(args.out_dir / "ros1_public_zeroshot.tsv", per_case)
    sc.write_tsv(args.out_dir / "ros1_public_zeroshot_summary.tsv", summary)
    for s in summary:
        print("\t".join(str(s[k]) for k in ("system", "top1_correct", "top3_correct")))


if __name__ == "__main__":
    main()
