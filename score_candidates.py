#!/usr/bin/env python3
"""Score candidate 3' acceptors with a trained MetaRanker-Linear model.

Input is a tab-separated candidate table (plain or .gz) with one row per candidate acceptor:
  - window_id         one fusion / breakpoint window; all of its candidates share this value
  - pos0              candidate acceptor position (any consistent coordinate; used for tie-breaks)
  - candidate_label   optional, a readable name such as "E34" (defaults to "pos0=<pos0>")
  - the 39 feature columns listed in the model JSON ("features")
Rows of one window do not need to be contiguous. See README.md, "Input format".

Outputs:
  - <out-prefix>.windows.tsv     one row per window: top-1, probability, entropy, defer flag, top-3
  - <out-prefix>.candidates.tsv  one row per candidate with its softmax probability and rank

Usage:
  python3 -B score_candidates.py --candidates my_candidates.tsv --out-prefix results/my_fusions
"""
import argparse
import csv
import gzip
import json
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "results" / "final_linear_model.json"

DEFER_PROB_THRESHOLD = 0.75
DEFER_ENTROPY_THRESHOLD = 1.00


def read_tsv(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_tsv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_model(path=DEFAULT_MODEL):
    model = json.loads(Path(path).read_text())
    n = len(model["features"])
    for key in ("weights", "scaler_mean", "scaler_scale"):
        if len(model[key]) != n:
            raise ValueError(f"model {key} has {len(model[key])} entries, expected {n}")
    return model


def validate_columns(rows, features):
    if not rows:
        raise ValueError("candidate table is empty")
    cols = set(rows[0])
    missing = [c for c in ["window_id", "pos0", *features] if c not in cols]
    if missing:
        raise ValueError(f"candidate table is missing columns: {', '.join(missing)}")


def entropy_bits(probs):
    return -float(sum(p * math.log2(p) for p in probs if p > 1e-15))


def score_window(model, cand_rows):
    """Return (probabilities, order) for the candidates of one window."""
    fnames = model["features"]
    X = np.array([[float(r[f]) for f in fnames] for r in cand_rows], dtype=float)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"non-finite feature value in window {cand_rows[0]['window_id']}")
    X_std = (X - np.asarray(model["scaler_mean"])) / np.asarray(model["scaler_scale"])
    logits = X_std @ np.asarray(model["weights"])
    probs = np.exp(logits - logsumexp(logits))
    pos = np.array([int(r["pos0"]) for r in cand_rows])
    # Highest probability first; ties broken by the upstream-most position.
    order = np.lexsort((pos, -probs))
    return probs, order


def label_of(row):
    return row.get("candidate_label") or f"pos0={row['pos0']}"


def score_table(model, rows):
    validate_columns(rows, model["features"])
    by_window = OrderedDict()
    for r in rows:
        by_window.setdefault(r["window_id"], []).append(r)

    window_out, cand_out = [], []
    for wid, cands in by_window.items():
        probs, order = score_window(model, cands)
        top1_p = float(probs[order[0]])
        ent = entropy_bits(probs)
        defer = 1 if (top1_p < DEFER_PROB_THRESHOLD or ent > DEFER_ENTROPY_THRESHOLD) else 0
        window_out.append({
            "window_id": wid,
            "n_candidates": len(cands),
            "meta_top1": label_of(cands[order[0]]),
            "meta_top1_pos0": cands[order[0]]["pos0"],
            "meta_top1_prob": f"{top1_p:.4f}",
            "meta_entropy_bits": f"{ent:.4f}",
            "defer_to_rna": defer,
            "meta_top3": ";".join(f"{label_of(cands[i])}:{probs[i]:.3f}" for i in order[:3]),
        })
        rank = {int(i): k + 1 for k, i in enumerate(order)}
        for i, r in enumerate(cands):
            cand_out.append({
                "window_id": wid,
                "pos0": r["pos0"],
                "candidate_label": label_of(r),
                "meta_prob": f"{probs[i]:.6f}",
                "meta_rank": rank[i],
            })
    return window_out, cand_out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-prefix", type=Path, required=True)
    args = ap.parse_args(argv)

    model = load_model(args.model)
    windows, cands = score_table(model, read_tsv(args.candidates))
    write_tsv(Path(f"{args.out_prefix}.windows.tsv"), windows)
    write_tsv(Path(f"{args.out_prefix}.candidates.tsv"), cands)
    n_defer = sum(w["defer_to_rna"] for w in windows)
    print(f"Scored {len(windows)} windows ({len(cands)} candidates); {n_defer} flagged defer_to_rna.")


if __name__ == "__main__":
    main()
