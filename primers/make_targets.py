#!/usr/bin/env python3
"""Turn MetaRanker top-3 calls into the target table read by design_primers.py.

Reads a MetaRanker per-window table with a `meta_top3` column ("E34:0.888;E35:0.034;E36:0.028",
as written by score_candidates.py or zeroshot_ros1.py), maps each acceptor label to a
transcript and exon number with a label map (label, transcript, exon), and writes one row per
candidate junction. Unannotated candidates ("pos0=..." or labels missing from the map) are
reported and skipped, because their cDNA template cannot be taken from a transcript.

Usage:
  python3 -B primers/make_targets.py --windows results/ros1_public_zeroshot.tsv \
      --label-map primers/ros1_label_map_gencode_v46.tsv \
      --partner-transcript ENST00000009530.13 --partner-exon 6 --out targets.tsv
"""
import argparse
import csv
import sys
from pathlib import Path


def read_tsv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--label-map", type=Path, required=True)
    ap.add_argument("--partner-transcript", required=True)
    ap.add_argument("--partner-exon", required=True, type=int)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args(argv)

    label_map = {r["label"]: r for r in read_tsv(args.label_map)}
    rows, skipped = [], []
    for w in read_tsv(args.windows):
        labels = [x.rsplit(":", 1)[0] for x in w["meta_top3"].split(";")][: args.top]
        for rank, lab in enumerate(labels, 1):
            m = label_map.get(lab)
            if m is None:
                skipped.append(f"{w['window_id']} rank {rank} ({lab})")
                continue
            rows.append({
                "sample_id": w["window_id"],
                "rank": rank,
                "partner_transcript": args.partner_transcript,
                "partner_exon": args.partner_exon,
                "acceptor_transcript": m["transcript"],
                "acceptor_exon": m["exon"],
                "acceptor_label": lab,
            })
    if not rows:
        sys.exit("no mappable targets")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    print(f"Wrote {len(rows)} targets to {args.out}")
    for s in skipped:
        print(f"skipped (no transcript exon for label): {s}", file=sys.stderr)


if __name__ == "__main__":
    main()
