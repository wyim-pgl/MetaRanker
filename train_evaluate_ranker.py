#!/usr/bin/env python3
"""Train and evaluate leakage-free multi-model splicing meta-rankers on PCAWG.

Uses 5-fold StratifiedGroupKFold grouped by patient/fusion connected components
(no wgs_aliquot_id and no fusion_id ever crosses folds). Tunes hyperparameters via
nested inner StratifiedGroupKFold.

Inputs (inside the repository):
  - data/pcawg_candidates.tsv.gz  (candidate table built by build_candidates.py)
  - data/pcawg_upstream/alphagenome/alphagenome_pcawg_eval_per_window.tsv.gz
    (official AlphaGenome 1 Mb top-downstream call per window, used as a baseline)

Outputs under results/ (or --out-dir):
  - cv_performance.tsv
  - mcnemar_tests.tsv
  - feature_weights.tsv
  - calibration_abstention.tsv
  - pcawg_oof_predictions.tsv.gz
  - final_linear_model.json
  - defer_gate_pcawg.tsv

Usage: python3 -B train_evaluate_ranker.py [--candidates F] [--ag-eval F] [--out-dir DIR]
"""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RES_DIR = HERE / "results"
CANDIDATES = HERE / "data" / "pcawg_candidates.tsv.gz"
AG_EVAL = HERE / "data" / "pcawg_upstream" / "alphagenome" / "alphagenome_pcawg_eval_per_window.tsv.gz"
DEFER_PROB_THRESHOLD = 0.75  # also used by score_candidates.py
DEFER_ENTROPY_THRESHOLD = 1.00
SEED = 20261201
N_BOOT = 2000

BASE_FEATURES = [
    "ag_polya_log1p",
    "ag_polya_share_all",
    "ag_polya_share_down",
    "ag_polya_rank_inv",
    "ag_polya_is_top",
    "ag_polya_margin_to_top",
    "ag_total_share_down",
    "ag_polya_minus_total",
    "ag_donor_returned",
    "ag_donor_total_log1p",
    "sa_score",
    "sa_present",
    "sa_rank_inv",
    "sa_is_first_ge_05",
    "sa_is_top_annot",
    "sa_max_upstream",
    "sa_delta_upstream",
    "pa_p_splice",
    "pa_usage",
    "pa_present",
    "pa_rank_inv",
    "pa_is_first_ge_05",
    "pa_is_top_annot",
    "pa_max_upstream",
    "pa_delta_upstream",
    "n_models_top1",
    "n_models_top_score",
    "n_models_strong",
    "mean_score_3m",
    "max_score_3m",
    "min_score_3m",
    "std_score_3m",
    "log1p_dist_from_bkpt",
    "is_annotated",
    "is_first_annot_downstream",
    "annot_order_inv",
    "n_annot_upstream",
    "is_bkpt_lt_50bp",
    "is_bkpt_lt_100bp",
]

FRAME_FEATURES = BASE_FEATURES + [
    "dna_frame_known",
    "dna_next_exon_out_of_frame",
    "dna_next_exon_in_frame",
]


def open_text(path):
    path = Path(path)
    return gzip.open(path, "rt", newline="") if path.suffix == ".gz" else open(path, newline="")


def load_candidates(path=None):
    with open_text(path or CANDIDATES) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return rows


def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def group_slices(wids_col):
    """Return list of (wid, start_idx, end_idx) assuming rows are contiguous by window_id."""
    slices = []
    cur = wids_col[0]
    s = 0
    for i, w in enumerate(wids_col):
        if w != cur:
            slices.append((cur, s, i))
            cur = w
            s = i
    slices.append((cur, s, len(wids_col)))
    return slices


def fit_listwise_softmax(X, y, sls, l2_alpha):
    """Minimize sum_f -log softmax(X_f @ w)[y_f] + 0.5 * l2_alpha * ||w||^2 (vectorized)."""
    d = X.shape[1]
    n_f = len(sls)
    fid = np.empty(len(y), dtype=int)
    pos_idx = np.empty(n_f, dtype=int)
    for k, (_, s, e) in enumerate(sls):
        fid[s:e] = k
        pos_idx[k] = s + int(np.argmax(y[s:e]))

    def obj_grad(w):
        logits = X @ w
        max_l = np.full(n_f, -np.inf)
        np.maximum.at(max_l, fid, logits)
        exp_l = np.exp(logits - max_l[fid])
        sum_e = np.zeros(n_f)
        np.add.at(sum_e, fid, exp_l)
        probs = exp_l / sum_e[fid]
        loss = float(np.sum(max_l + np.log(sum_e) - logits[pos_idx])) / n_f + 0.5 * l2_alpha * float(np.dot(w, w))
        grad_logits = probs
        grad_logits[pos_idx] -= 1.0
        grad = (X.T @ grad_logits) / n_f + l2_alpha * w
        return loss, grad

    res = minimize(obj_grad, np.zeros(d), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x


def predict_listwise_probs(X, w, sls):
    logits = X @ w
    probs = np.zeros(len(logits), dtype=float)
    for _, s, e in sls:
        lg = logits[s:e]
        probs[s:e] = np.exp(lg - logsumexp(lg))
    return probs


def predict_gbdt_probs(clf, X, sls, temp=1.0):
    raw = clf.decision_function(X) / temp
    probs = np.zeros(len(raw), dtype=float)
    for _, s, e in sls:
        lg = raw[s:e]
        probs[s:e] = np.exp(lg - logsumexp(lg))
    return probs


def tune_linear_alpha(X_tr, y_tr, sl_tr, g_tr, cv_g_tr):
    alphas = [0.1, 1.0, 5.0, 20.0]
    wids_tr = [w for w, _, _ in sl_tr]
    inner_cv = StratifiedGroupKFold(n_splits=3)
    # split at fusion level
    best_alpha, best_nll = 1.0, float("inf")
    f_idx_map = {w: (s, e) for w, s, e in sl_tr}
    for alpha in alphas:
        nlls = []
        for it_f, iv_f in inner_cv.split(wids_tr, g_tr, cv_g_tr):
            tr_idx = np.concatenate([np.arange(f_idx_map[wids_tr[i]][0], f_idx_map[wids_tr[i]][1]) for i in it_f])
            va_idx = np.concatenate([np.arange(f_idx_map[wids_tr[i]][0], f_idx_map[wids_tr[i]][1]) for i in iv_f])
            scaler = StandardScaler()
            X_it = scaler.fit_transform(X_tr[tr_idx])
            X_iv = scaler.transform(X_tr[va_idx])
            sl_it = [(wids_tr[i], *local_range) for local_range, i in zip(_compact_ranges(sl_tr, it_f), it_f)]
            sl_iv = [(wids_tr[i], *local_range) for local_range, i in zip(_compact_ranges(sl_tr, iv_f), iv_f)]
            w = fit_listwise_softmax(X_it, y_tr[tr_idx], sl_it, alpha)
            p_iv = predict_listwise_probs(X_iv, w, sl_iv)
            y_iv = y_tr[va_idx]
            for _, s, e in sl_iv:
                p_true = max(p_iv[s:e][np.argmax(y_iv[s:e])], 1e-12)
                nlls.append(-math.log(p_true))
        mean_nll = float(np.mean(nlls))
        if mean_nll < best_nll:
            best_nll = mean_nll
            best_alpha = alpha
    return best_alpha


def _compact_ranges(sls, idx_subset):
    out = []
    cur = 0
    for i in idx_subset:
        _, s, e = sls[i]
        ln = e - s
        out.append((cur, cur + ln))
        cur += ln
    return out


def tune_gbdt_params(X_tr, y_tr, sl_tr, g_tr, cv_g_tr):
    grid = [
        (2, 5.0, 20),
        (3, 10.0, 25),
    ]
    wids_tr = [w for w, _, _ in sl_tr]
    inner_cv = StratifiedGroupKFold(n_splits=3)
    f_idx_map = {w: (s, e) for w, s, e in sl_tr}
    best_cfg, best_nll = (2, 10.0, 20), float("inf")
    for md, l2, msl in grid:
        nlls = []
        for it_f, iv_f in inner_cv.split(wids_tr, g_tr, cv_g_tr):
            tr_idx = np.concatenate([np.arange(f_idx_map[wids_tr[i]][0], f_idx_map[wids_tr[i]][1]) for i in it_f])
            va_idx = np.concatenate([np.arange(f_idx_map[wids_tr[i]][0], f_idx_map[wids_tr[i]][1]) for i in iv_f])
            sl_iv = [(wids_tr[i], *lr) for lr, i in zip(_compact_ranges(sl_tr, iv_f), iv_f)]
            clf = HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=md,
                l2_regularization=l2,
                min_samples_leaf=msl,
                learning_rate=0.05,
                random_state=SEED,
            )
            clf.fit(X_tr[tr_idx], y_tr[tr_idx])
            p_iv = predict_gbdt_probs(clf, X_tr[va_idx], sl_iv)
            y_iv = y_tr[va_idx]
            for _, s, e in sl_iv:
                p_true = max(p_iv[s:e][np.argmax(y_iv[s:e])], 1e-12)
                nlls.append(-math.log(p_true))
        mean_nll = float(np.mean(nlls))
        if mean_nll < best_nll:
            best_nll = mean_nll
            best_cfg = (md, l2, msl)
    return best_cfg


def cluster_bootstrap_ci(vals, clusters, weights=None, n_boot=N_BOOT, seed=SEED):
    """Clustered bootstrap 95% CI over connected components."""
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=float)
    w_arr = np.ones_like(vals) if weights is None else np.asarray(weights, dtype=float)
    comp_to_idx = defaultdict(list)
    for i, c in enumerate(clusters):
        comp_to_idx[c].append(i)
    comp_list = [np.asarray(v, dtype=int) for v in comp_to_idx.values()]
    n_c = len(comp_list)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([comp_list[j] for j in pick])
        boots[b] = np.sum(vals[idx] * w_arr[idx]) / np.sum(w_arr[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def compute_ece(p_top, correct, n_bins=10):
    p_top = np.asarray(p_top, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p_top)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_top >= lo) & (p_top <= hi if i == n_bins - 1 else p_top < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(p_top[mask])))
    return float(ece)


def holm_adjust(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 0.0
    for k, idx in enumerate(order):
        val = min(1.0, (m - k) * pvals[idx])
        prev = max(prev, val)
        q[idx] = prev
    return q


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", type=Path, default=CANDIDATES)
    ap.add_argument("--ag-eval", type=Path, default=AG_EVAL)
    ap.add_argument("--out-dir", type=Path, default=RES_DIR)
    return ap.parse_args(argv)


def main(argv=None):
    global RES_DIR
    args = parse_args(argv)
    RES_DIR = args.out_dir
    RES_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_candidates(args.candidates)
    wids_col = [r["window_id"] for r in rows]
    sls = group_slices(wids_col)
    n_fusions = len(sls)
    assert n_fusions == 492

    # Per-fusion metadata
    f_meta = []
    for wid, s, e in sls:
        r0 = rows[s]
        f_meta.append({
            "window_id": wid,
            "cv_group": r0["cv_group"],
            "wgs_aliquot_id": r0["wgs_aliquot_id"],
            "fusion_id": r0["fusion_id"],
            "group": r0["group"],
            "y_strat": 1 if r0["group"] == "case" else 0,
            "s": s,
            "e": e,
        })

    y_all = np.array([int(r["y"]) for r in rows], dtype=int)
    X_base = np.array([[float(r[c]) for c in BASE_FEATURES] for r in rows], dtype=float)
    X_frame = np.array([[float(r[c]) for c in FRAME_FEATURES] for r in rows], dtype=float)

    outer_cv = StratifiedGroupKFold(n_splits=5)
    f_wids = [m["window_id"] for m in f_meta]
    f_strat = np.array([m["y_strat"] for m in f_meta])
    f_groups = np.array([m["cv_group"] for m in f_meta])

    oof_probs = {
        "MetaRanker_Linear": np.zeros(len(rows)),
        "MetaRanker_GBDT": np.zeros(len(rows)),
        "MetaRanker_Linear_WithFrame": np.zeros(len(rows)),
    }
    fold_weights = []
    fold_assignments = np.zeros(n_fusions, dtype=int)

    for fold_idx, (tr_f, te_f) in enumerate(outer_cv.split(f_wids, f_strat, f_groups), 1):
        # Verify zero patient or fusion_id leakage
        tr_pats = {f_meta[i]["wgs_aliquot_id"] for i in tr_f}
        te_pats = {f_meta[i]["wgs_aliquot_id"] for i in te_f}
        tr_fids = {f_meta[i]["fusion_id"] for i in tr_f}
        te_fids = {f_meta[i]["fusion_id"] for i in te_f}
        assert not (tr_pats & te_pats), f"Fold {fold_idx} patient leakage!"
        assert not (tr_fids & te_fids), f"Fold {fold_idx} fusion_id leakage!"
        for i in te_f:
            fold_assignments[i] = fold_idx

        tr_row_idx = np.concatenate([np.arange(f_meta[i]["s"], f_meta[i]["e"]) for i in tr_f])
        te_row_idx = np.concatenate([np.arange(f_meta[i]["s"], f_meta[i]["e"]) for i in te_f])

        sl_tr = [(f_meta[i]["window_id"], *lr) for lr, i in zip(_compact_ranges(sls, tr_f), tr_f)]
        sl_te = [(f_meta[i]["window_id"], *lr) for lr, i in zip(_compact_ranges(sls, te_f), te_f)]
        g_tr = f_strat[tr_f]
        cv_g_tr = f_groups[tr_f]

        # 1) MetaRanker_Linear (splicing only)
        alpha_b = tune_linear_alpha(X_base[tr_row_idx], y_all[tr_row_idx], sl_tr, g_tr, cv_g_tr)
        sc_b = StandardScaler()
        Xb_tr = sc_b.fit_transform(X_base[tr_row_idx])
        Xb_te = sc_b.transform(X_base[te_row_idx])
        w_b = fit_listwise_softmax(Xb_tr, y_all[tr_row_idx], sl_tr, alpha_b)
        oof_probs["MetaRanker_Linear"][te_row_idx] = predict_listwise_probs(Xb_te, w_b, sl_te)
        fold_weights.append((fold_idx, alpha_b, w_b))

        # 2) MetaRanker_GBDT (splicing only)
        md, l2, msl = tune_gbdt_params(X_base[tr_row_idx], y_all[tr_row_idx], sl_tr, g_tr, cv_g_tr)
        clf = HistGradientBoostingClassifier(
            max_iter=150, max_depth=md, l2_regularization=l2, min_samples_leaf=msl,
            learning_rate=0.05, random_state=SEED,
        )
        clf.fit(X_base[tr_row_idx], y_all[tr_row_idx])
        oof_probs["MetaRanker_GBDT"][te_row_idx] = predict_gbdt_probs(clf, X_base[te_row_idx], sl_te)

        # 3) MetaRanker_Linear_WithFrame
        alpha_f = tune_linear_alpha(X_frame[tr_row_idx], y_all[tr_row_idx], sl_tr, g_tr, cv_g_tr)
        sc_f = StandardScaler()
        Xf_tr = sc_f.fit_transform(X_frame[tr_row_idx])
        Xf_te = sc_f.transform(X_frame[te_row_idx])
        w_f = fit_listwise_softmax(Xf_tr, y_all[tr_row_idx], sl_tr, alpha_f)
        oof_probs["MetaRanker_Linear_WithFrame"][te_row_idx] = predict_listwise_probs(Xf_te, w_f, sl_te)

        print(f"Fold {fold_idx}: n_tr={len(tr_f)} n_te={len(te_f)} alpha_base={alpha_b} gbdt=({md},{l2},{msl}) alpha_frame={alpha_f}", flush=True)

    # Fit final all-PCAWG MetaRanker_Linear (for zero-shot ROS1 transfer)
    alpha_final = tune_linear_alpha(X_base, y_all, sls, f_strat, f_groups)
    sc_final = StandardScaler()
    Xb_all = sc_final.fit_transform(X_base)
    w_final = fit_listwise_softmax(Xb_all, y_all, sls, alpha_final)

    model_json = {
        "features": BASE_FEATURES,
        "alpha": alpha_final,
        "scaler_mean": [float(x) for x in sc_final.mean_],
        "scaler_scale": [float(x) for x in sc_final.scale_],
        "weights": [float(x) for x in w_final],
        "n_pcawg_fusions": n_fusions,
        "n_pcawg_candidates": len(rows),
    }
    (RES_DIR / "final_linear_model.json").write_text(json.dumps(model_json, indent=2) + "\n")

    # Feature weights table
    w_mat = np.array([w for _, _, w in fold_weights])
    fw_rows = []
    for j, fname in enumerate(BASE_FEATURES):
        fw_rows.append({
            "feature": fname,
            "cv_mean_weight": f"{np.mean(w_mat[:, j]):.6f}",
            "cv_sd_weight": f"{np.std(w_mat[:, j], ddof=1):.6f}",
            "abs_cv_mean": f"{abs(np.mean(w_mat[:, j])):.6f}",
            "final_all_pcawg_weight": f"{w_final[j]:.6f}",
        })
    fw_rows.sort(key=lambda r: -float(r["abs_cv_mean"]))
    write_tsv(RES_DIR / "feature_weights.tsv", fw_rows)

    # Zero-parameter baselines scored over the exact same candidate pool
    # Note: for rules that can abstain (AG no signal, SA/PA no >=0.5), preserve exact rule semantics!
    def baseline_scores(mode, s, e):
        sub = rows[s:e]
        if mode == "AG_polyA_top_downstream":
            vals = np.array([float(r["ag_polya_share_down"]) for r in sub])
            if np.max(vals) <= 0.0:
                return None, np.zeros(len(sub))
            return int(np.argmax(vals)), vals
        if mode == "SA_first_ge_0.5":
            picks = [i for i, r in enumerate(sub) if r["sa_is_first_ge_05"] == "1"]
            vals = np.array([float(r["sa_score"]) for r in sub])
            return (picks[0] if picks else None), vals
        if mode == "SA_top_annotated":
            vals = np.array([float(r["sa_score"]) if r["is_annotated"] == "1" else -1.0 for r in sub])
            return (int(np.argmax(vals)) if np.max(vals) >= 0 else None), np.maximum(vals, 0.0)
        if mode == "PA_first_any_ge_0.5":
            picks = [i for i, r in enumerate(sub) if r["pa_is_first_ge_05"] == "1"]
            vals = np.array([float(r["pa_p_splice"]) for r in sub])
            return (picks[0] if picks else None), vals
        if mode == "PA_top_annotated":
            vals = np.array([float(r["pa_p_splice"]) if r["is_annotated"] == "1" else -1.0 for r in sub])
            return (int(np.argmax(vals)) if np.max(vals) >= 0 else None), np.maximum(vals, 0.0)
        if mode == "Unsup_3M_Mean":
            vals = np.array([float(r["mean_score_3m"]) for r in sub])
            return int(np.argmax(vals)), vals
        raise ValueError(mode)

    all_systems = [
        "AG_polyA_1Mb_official",
        "AG_polyA_top_downstream",
        "SA_first_ge_0.5",
        "SA_top_annotated",
        "PA_first_any_ge_0.5",
        "PA_top_annotated",
        "Unsup_3M_Mean",
        "MetaRanker_Linear",
        "MetaRanker_GBDT",
        "MetaRanker_Linear_WithFrame",
    ]

    ag_official_eval = {}
    with open_text(args.ag_eval) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["track"] == "polyA_plus":
                ag_official_eval[r["window_id"]] = r

    # Per-fusion evaluation records
    per_fusion = {sys_name: [] for sys_name in all_systems}
    oof_out = []

    for fi, m in enumerate(f_meta):
        s, e = m["s"], m["e"]
        y_f = y_all[s:e]
        true_local = int(np.argmax(y_f))

        for sys_name in all_systems:
            if sys_name == "AG_polyA_1Mb_official":
                r_ag = ag_official_eval[m["window_id"]]
                top_1m = r_ag["top_downstream_acceptor0"]
                obs_1m = r_ag["observed_acceptor0"]
                top1_ok = 1 if (top_1m not in ("NA", "") and obs_1m not in ("NA", "") and int(top_1m) == int(obs_1m)) else 0
                pick, sc = baseline_scores("AG_polyA_top_downstream", s, e)
                order = np.argsort(-sc, kind="mergesort")
                rank_true = int(np.where(order == true_local)[0][0]) + 1
                per_fusion[sys_name].append({
                    "top1": top1_ok,
                    "top2": 1 if (sc[true_local] > 0 and rank_true <= 2) else 0,
                    "top3": 1 if (sc[true_local] > 0 and rank_true <= 3) else 0,
                    "rr": (1.0 / rank_true) if sc[true_local] > 0 else 0.0,
                    "brier": float("nan"),
                    "nll": float("nan"),
                    "p_top1": float(np.max(sc)),
                    "entropy_bits": float("nan"),
                    "p_true": float(sc[true_local]),
                })
            elif sys_name in oof_probs:
                p_f = oof_probs[sys_name][s:e]
                order = np.argsort(-p_f, kind="mergesort")
                top1_idx = int(order[0])
                top1_p = float(p_f[top1_idx])
                p_true = float(p_f[true_local])
                rank_true = int(np.where(order == true_local)[0][0]) + 1
                brier = float(np.sum((p_f - y_f) ** 2))
                nll = -math.log(max(p_true, 1e-12))
                ent = -float(np.sum([p * math.log2(p) for p in p_f if p > 1e-15]))
                per_fusion[sys_name].append({
                    "top1": 1 if top1_idx == true_local else 0,
                    "top2": 1 if rank_true <= 2 else 0,
                    "top3": 1 if rank_true <= 3 else 0,
                    "rr": 1.0 / rank_true,
                    "brier": brier,
                    "nll": nll,
                    "p_top1": top1_p,
                    "entropy_bits": ent,
                    "p_true": p_true,
                })
            else:
                pick, sc = baseline_scores(sys_name, s, e)
                top1_ok = 1 if (pick is not None and pick == true_local) else 0
                order = np.argsort(-sc, kind="mergesort")
                rank_true = int(np.where(order == true_local)[0][0]) + 1
                sc_sum = float(np.sum(sc))
                p_pseudo = sc / sc_sum if sc_sum > 0 else np.full(len(sc), 1.0 / len(sc))
                per_fusion[sys_name].append({
                    "top1": top1_ok,
                    "top2": 1 if (sc[true_local] > 0 and rank_true <= 2) else 0,
                    "top3": 1 if (sc[true_local] > 0 and rank_true <= 3) else 0,
                    "rr": (1.0 / rank_true) if sc[true_local] > 0 else 0.0,
                    "brier": float("nan"),
                    "nll": float("nan"),
                    "p_top1": float(np.max(p_pseudo)),
                    "entropy_bits": float("nan"),
                    "p_true": float(p_pseudo[true_local]),
                })

        # Save OOF summary row per fusion
        p_lin = oof_probs["MetaRanker_Linear"][s:e]
        p_gbd = oof_probs["MetaRanker_GBDT"][s:e]
        top_lin = int(np.argmax(p_lin))
        top_gbd = int(np.argmax(p_gbd))
        ent_lin = -float(np.sum([p * math.log2(p) for p in p_lin if p > 1e-15]))
        oof_out.append({
            "window_id": m["window_id"],
            "fold": int(fold_assignments[fi]),
            "cv_group": m["cv_group"],
            "group": m["group"],
            "category": rows[s]["category"],
            "n_candidates": e - s,
            "observed_pos0": rows[s + true_local]["pos0"],
            "linear_top1_pos0": rows[s + top_lin]["pos0"],
            "linear_top1_prob": f"{p_lin[top_lin]:.6f}",
            "linear_entropy_bits": f"{ent_lin:.6f}",
            "linear_true_prob": f"{p_lin[true_local]:.6f}",
            "linear_correct": 1 if top_lin == true_local else 0,
            "gbdt_top1_pos0": rows[s + top_gbd]["pos0"],
            "gbdt_top1_prob": f"{p_gbd[top_gbd]:.6f}",
            "gbdt_correct": 1 if top_gbd == true_local else 0,
            "ag_correct": per_fusion["AG_polyA_top_downstream"][fi]["top1"],
            "sa_correct": per_fusion["SA_first_ge_0.5"][fi]["top1"],
            "pa_correct": per_fusion["PA_first_any_ge_0.5"][fi]["top1"],
        })

    write_tsv(RES_DIR / "pcawg_oof_predictions.tsv.gz", oof_out)

    # Empirical PCAWG prevalence weights: 1,306 first_downstream vs 153 non-first_downstream cases
    w_ctrl = (1306.0 / (1306.0 + 153.0)) / (383.0 / 492.0)
    w_case = (153.0 / (1306.0 + 153.0)) / (109.0 / 492.0)

    cv_rows = []
    for eval_scope in ("case", "control", "combined", "prevalence_reweighted"):
        if eval_scope in ("case", "control"):
            idxs = [i for i, m in enumerate(f_meta) if m["group"] == eval_scope]
            wts = None
        elif eval_scope == "combined":
            idxs = list(range(n_fusions))
            wts = None
        else:
            idxs = list(range(n_fusions))
            wts = [w_case if f_meta[i]["group"] == "case" else w_ctrl for i in idxs]

        clusters = [f_meta[i]["cv_group"] for i in idxs]
        for sys_name in all_systems:
            recs = [per_fusion[sys_name][i] for i in idxs]
            t1 = [r["top1"] for r in recs]
            t2 = [r["top2"] for r in recs]
            t3 = [r["top3"] for r in recs]
            rr = [r["rr"] for r in recs]
            w_arr = np.ones(len(idxs)) if wts is None else np.asarray(wts)
            acc1 = float(np.average(t1, weights=w_arr))
            acc2 = float(np.average(t2, weights=w_arr))
            acc3 = float(np.average(t3, weights=w_arr))
            mrr = float(np.average(rr, weights=w_arr))
            lo1, hi1 = cluster_bootstrap_ci(t1, clusters, wts)
            lo3, hi3 = cluster_bootstrap_ci(t3, clusters, wts)
            brier_vals = [r["brier"] for r in recs]
            nll_vals = [r["nll"] for r in recs]
            has_prob = not math.isnan(brier_vals[0])
            brier_m = float(np.average(brier_vals, weights=w_arr)) if has_prob else float("nan")
            nll_m = float(np.average(nll_vals, weights=w_arr)) if has_prob else float("nan")
            ece = compute_ece([r["p_top1"] for r in recs], t1) if (has_prob and wts is None) else float("nan")
            cv_rows.append({
                "scope": eval_scope,
                "system": sys_name,
                "n_fusions": len(idxs),
                "top1_n": sum(t1) if wts is None else "weighted",
                "top1_acc": f"{acc1:.4f}",
                "top1_ci95_lo": f"{lo1:.4f}",
                "top1_ci95_hi": f"{hi1:.4f}",
                "top2_acc": f"{acc2:.4f}",
                "top3_acc": f"{acc3:.4f}",
                "top3_ci95_lo": f"{lo3:.4f}",
                "top3_ci95_hi": f"{hi3:.4f}",
                "mrr": f"{mrr:.4f}",
                "brier": "NA" if math.isnan(brier_m) else f"{brier_m:.4f}",
                "nll": "NA" if math.isnan(nll_m) else f"{nll_m:.4f}",
                "ece": "NA" if math.isnan(ece) else f"{ece:.4f}",
            })
    write_tsv(RES_DIR / "cv_performance.tsv", cv_rows)

    # Pairwise Exact McNemar tests vs baselines
    mc_rows = []
    comparators = [
        "AG_polyA_1Mb_official",
        "AG_polyA_top_downstream",
        "SA_first_ge_0.5",
        "SA_top_annotated",
        "PA_first_any_ge_0.5",
        "Unsup_3M_Mean",
    ]
    for scope in ("case", "control", "combined"):
        idxs = [i for i, m in enumerate(f_meta) if scope == "combined" or m["group"] == scope]
        raw_ps = []
        tmp = []
        for meta_m in ("MetaRanker_Linear", "MetaRanker_GBDT"):
            for base_m in comparators:
                a_only = sum(1 for i in idxs if per_fusion[meta_m][i]["top1"] == 1 and per_fusion[base_m][i]["top1"] == 0)
                b_only = sum(1 for i in idxs if per_fusion[meta_m][i]["top1"] == 0 and per_fusion[base_m][i]["top1"] == 1)
                both = sum(1 for i in idxs if per_fusion[meta_m][i]["top1"] == 1 and per_fusion[base_m][i]["top1"] == 1)
                neither = sum(1 for i in idxs if per_fusion[meta_m][i]["top1"] == 0 and per_fusion[base_m][i]["top1"] == 0)
                disc = a_only + b_only
                p_val = 1.0 if disc == 0 else float(binomtest(a_only, disc, 0.5).pvalue)
                acc_m = sum(per_fusion[meta_m][i]["top1"] for i in idxs) / len(idxs)
                acc_b = sum(per_fusion[base_m][i]["top1"] for i in idxs) / len(idxs)
                raw_ps.append(p_val)
                tmp.append({
                    "scope": scope,
                    "meta_model": meta_m,
                    "baseline": base_m,
                    "n_paired": len(idxs),
                    "meta_acc": f"{acc_m:.4f}",
                    "baseline_acc": f"{acc_b:.4f}",
                    "delta_acc": f"{acc_m - acc_b:+.4f}",
                    "meta_only_correct": a_only,
                    "baseline_only_correct": b_only,
                    "both_correct": both,
                    "neither_correct": neither,
                    "mcnemar_exact_p": f"{p_val:.4g}",
                })
        qs = holm_adjust(raw_ps)
        for row, q in zip(tmp, qs):
            row["holm_p"] = f"{q:.4g}"
            mc_rows.append(row)
    write_tsv(RES_DIR / "mcnemar_tests.tsv", mc_rows)

    # Selective Prediction / Risk-Coverage Curve (by p_top1 and by -entropy)
    ab_rows = []
    for sys_name in ("MetaRanker_Linear", "MetaRanker_GBDT"):
        for scope in ("case", "control", "combined"):
            idxs = [i for i, m in enumerate(f_meta) if scope == "combined" or m["group"] == scope]
            for criterion in ("top1_prob", "neg_entropy_bits"):
                scored = []
                for i in idxs:
                    r = per_fusion[sys_name][i]
                    sc = r["p_top1"] if criterion == "top1_prob" else -r["entropy_bits"]
                    scored.append((sc, r["top1"], r["p_top1"], r["entropy_bits"]))
                scored.sort(key=lambda x: -x[0])
                for cov in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
                    k_keep = max(1, int(round(cov * len(scored))))
                    kept = scored[:k_keep]
                    acc_k = sum(x[1] for x in kept) / k_keep
                    lo_k, hi_k = cluster_bootstrap_ci(
                        [x[1] for x in kept],
                        [f_meta[idxs[j]]["cv_group"] for j in range(k_keep)],
                    ) if False else (0.0, 0.0)
                    # proper exact binomial CI on kept slice + threshold
                    from scipy.stats import beta as sp_beta
                    n_ok = sum(x[1] for x in kept)
                    lo_k = 0.0 if n_ok == 0 else float(sp_beta.ppf(0.025, n_ok, k_keep - n_ok + 1))
                    hi_k = 1.0 if n_ok == k_keep else float(sp_beta.ppf(0.975, n_ok + 1, k_keep - n_ok))
                    ab_rows.append({
                        "model": sys_name,
                        "scope": scope,
                        "criterion": criterion,
                        "target_coverage": f"{cov:.2f}",
                        "n_kept": k_keep,
                        "n_total": len(scored),
                        "actual_coverage": f"{k_keep / len(scored):.4f}",
                        "n_correct": n_ok,
                        "top1_acc": f"{acc_k:.4f}",
                        "ci95_lo": f"{lo_k:.4f}",
                        "ci95_hi": f"{hi_k:.4f}",
                        "min_top1_prob_in_slice": f"{min(x[2] for x in kept):.4f}",
                        "max_entropy_in_slice": f"{max(x[3] for x in kept):.4f}",
                    })
    write_tsv(RES_DIR / "calibration_abstention.tsv", ab_rows)

    # Fixed defer_to_rna gate (same thresholds as zero-shot scoring) applied to the OOF predictions
    gate_rows = []
    for scope in ("case", "control", "combined"):
        recs = [r for r in oof_out if scope == "combined" or r["group"] == scope]
        defer = [r for r in recs if float(r["linear_top1_prob"]) < DEFER_PROB_THRESHOLD
                 or float(r["linear_entropy_bits"]) > DEFER_ENTROPY_THRESHOLD]
        kept = [r for r in recs if r not in defer]
        n_ok_kept = sum(r["linear_correct"] for r in kept)
        n_ok_def = sum(r["linear_correct"] for r in defer)
        gate_rows.append({
            "model": "MetaRanker_Linear",
            "scope": scope,
            "rule": f"defer if top1_prob<{DEFER_PROB_THRESHOLD} or entropy_bits>{DEFER_ENTROPY_THRESHOLD}",
            "n_total": len(recs),
            "n_deferred": len(defer),
            "n_kept": len(kept),
            "kept_top1_correct": n_ok_kept,
            "kept_top1_acc": f"{n_ok_kept / len(kept):.4f}" if kept else "NA",
            "deferred_top1_correct": n_ok_def,
            "deferred_top1_acc": f"{n_ok_def / len(defer):.4f}" if defer else "NA",
        })
    write_tsv(RES_DIR / "defer_gate_pcawg.tsv", gate_rows)
    print("Meta-ranker CV evaluation complete.")


if __name__ == "__main__":
    main()
