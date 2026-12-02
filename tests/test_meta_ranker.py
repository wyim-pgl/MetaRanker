"""Tests for MetaRanker data integrity, leakage control, scoring and reproducibility.

Run from the repository root:
    python3 -B -m unittest discover -s tests -v
"""
import csv
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import score_candidates as sc  # noqa: E402
import train_evaluate_ranker as tr  # noqa: E402
import zeroshot_ros1 as zs  # noqa: E402

DATA = ROOT / "data"
RES = ROOT / "results"


def read_tsv(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


class TestCandidateTable(unittest.TestCase):
    def test_candidate_pool_has_exact_denominators_and_one_positive_per_window(self):
        rows = read_tsv(DATA / "pcawg_candidates.tsv.gz")
        self.assertEqual(len(rows), 12291)
        by_wid = {}
        for r in rows:
            by_wid.setdefault(r["window_id"], []).append(int(r["y"]))
        self.assertEqual(len(by_wid), 492)
        self.assertTrue(all(sum(v) == 1 for v in by_wid.values()))
        groups = {r["window_id"]: r["group"] for r in rows}
        self.assertEqual(sum(g == "case" for g in groups.values()), 109)
        self.assertEqual(sum(g == "control" for g in groups.values()), 383)
        self.assertEqual(len({r["cv_group"] for r in rows}), 263)

    def test_no_patient_or_fusion_id_crosses_folds(self):
        cand = {r["window_id"]: (r["wgs_aliquot_id"], r["fusion_id"])
                for r in read_tsv(DATA / "pcawg_candidates.tsv.gz")}
        oof = read_tsv(RES / "pcawg_oof_predictions.tsv.gz")
        self.assertEqual(len(oof), 492)
        pats, fids = {}, {}
        for r in oof:
            pat, fid = cand[r["window_id"]]
            pats.setdefault(r["fold"], set()).add(pat)
            fids.setdefault(r["fold"], set()).add(fid)
        folds = sorted(pats)
        self.assertEqual(len(folds), 5)
        for i, a in enumerate(folds):
            for b in folds[i + 1:]:
                self.assertEqual(pats[a] & pats[b], set())
                self.assertEqual(fids[a] & fids[b], set())

    def test_model_uses_39_features_and_no_rna_derived_frame(self):
        model = sc.load_model(RES / "final_linear_model.json")
        self.assertEqual(len(model["features"]), 39)
        self.assertNotIn("obs_inframe", model["features"])
        self.assertEqual(model["features"], tr.BASE_FEATURES)


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.model = sc.load_model(RES / "final_linear_model.json")

    def test_probabilities_sum_to_one_per_window(self):
        rows = read_tsv(DATA / "ros1_public_candidates.tsv")
        _, cands = sc.score_table(self.model, rows)
        totals = {}
        for c in cands:
            totals[c["window_id"]] = totals.get(c["window_id"], 0.0) + float(c["meta_prob"])
        self.assertEqual(len(totals), 6)
        for v in totals.values():
            self.assertAlmostEqual(v, 1.0, places=4)

    def test_missing_feature_column_raises(self):
        rows = read_tsv(DATA / "ros1_public_candidates.tsv")
        for r in rows:
            del r["sa_score"]
        with self.assertRaises(ValueError):
            sc.score_table(self.model, rows)

    def test_defer_flag_follows_thresholds(self):
        windows, _ = sc.score_table(self.model, read_tsv(DATA / "ros1_public_candidates.tsv"))
        for w in windows:
            expect = float(w["meta_top1_prob"]) < 0.75 or float(w["meta_entropy_bits"]) > 1.0
            self.assertEqual(w["defer_to_rna"], int(expect))


class TestPublicRos1ZeroShot(unittest.TestCase):
    def test_zeroshot_reproduces_committed_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            zs.main(["--out-dir", tmp])
            for name in ("ros1_public_zeroshot.tsv", "ros1_public_zeroshot_summary.tsv"):
                self.assertEqual((Path(tmp) / name).read_text(), (RES / name).read_text(), name)

    def test_every_intron32_case_is_deferred(self):
        rows = read_tsv(RES / "ros1_public_zeroshot.tsv")
        i32 = [r for r in rows if r["ros1_region"] == "intron32"]
        self.assertEqual(len(i32), 3)
        self.assertTrue(all(r["defer_to_rna"] == "1" for r in i32))


class TestCrossValidationReproduces(unittest.TestCase):
    """Retrain the full nested 5-fold CV (about 30-60 s) and compare with results/."""

    EXACT = ("scope", "system", "n_fusions", "top1_n", "top1_acc", "top1_ci95_lo", "top1_ci95_hi",
             "top2_acc", "top3_acc", "top3_ci95_lo", "top3_ci95_hi")
    TOLERANT = ("mrr", "brier", "nll", "ece")

    def test_retrained_cv_matches_committed_cv_performance(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr.main(["--out-dir", tmp])
            new = read_tsv(Path(tmp) / "cv_performance.tsv")
            new_model = json.loads((Path(tmp) / "final_linear_model.json").read_text())
        old = read_tsv(RES / "cv_performance.tsv")
        self.assertEqual(len(new), len(old))
        for a, b in zip(new, old):
            for col in self.EXACT:
                self.assertEqual(a[col], b[col], f"{b['scope']}/{b['system']}/{col}")
            for col in self.TOLERANT:
                if b[col] == "NA":
                    self.assertEqual(a[col], "NA")
                else:
                    self.assertAlmostEqual(float(a[col]), float(b[col]), delta=0.002,
                                           msg=f"{b['scope']}/{b['system']}/{col}")
        old_model = json.loads((RES / "final_linear_model.json").read_text())
        for wa, wb in zip(new_model["weights"], old_model["weights"]):
            self.assertAlmostEqual(wa, wb, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
