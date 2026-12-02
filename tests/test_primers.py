"""Tests for primers/design_primers.py on a small synthetic transcriptome.

Skipped when primer3-py, Biopython or BLAST+ are not installed
(pip install -r requirements-primers.txt; BLAST+ from your package manager or bioconda).
"""
import csv
import gzip
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "primers"))

try:
    import primer3  # noqa: F401
    import Bio  # noqa: F401
    HAVE_DEPS = shutil.which("blastn") is not None and shutil.which("makeblastdb") is not None
except ImportError:
    HAVE_DEPS = False

if HAVE_DEPS:
    import design_primers as dp


def random_seq(rng, n):
    return "".join(rng.choice("ACGT") for _ in range(n))


def write_reference(tmp, rng):
    """Partner TP (3 exons x 200 nt), acceptor TA (4 exons x 200 nt) and 30 unrelated transcripts."""
    tx = {"TP0001": random_seq(rng, 600), "TA0001": random_seq(rng, 800)}
    for i in range(30):
        tx[f"TX{i:04d}"] = random_seq(rng, 1500)
    fa = Path(tmp) / "tx.fa.gz"
    with gzip.open(fa, "wt") as fh:
        for tid, s in tx.items():
            fh.write(f">{tid}.1|GENE|x|y|{tid}-201|G|{len(s)}|\n{s}\n")
    gtf = Path(tmp) / "a.gtf"
    lines = []
    for tid, n_ex in (("TP0001", 3), ("TA0001", 4)):
        for e in range(1, n_ex + 1):
            start = 1000 + (e - 1) * 1000
            lines.append("\t".join(["chr1", "T", "exon", str(start), str(start + 199), ".", "+", ".",
                                    f'gene_id "G"; transcript_id "{tid}.1"; exon_number {e};']))
    for tid, s in tx.items():
        if tid.startswith("TX"):
            lines.append("\t".join(["chr2", "T", "exon", "1", str(len(s)), ".", "+", ".",
                                    f'gene_id "H"; transcript_id "{tid}.1"; exon_number 1;']))
    gtf.write_text("\n".join(lines) + "\n")
    targets = Path(tmp) / "targets.tsv"
    with open(targets, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["sample_id", "rank", "partner_transcript", "partner_exon",
                    "acceptor_transcript", "acceptor_exon", "acceptor_label"])
        for rank, ex in ((1, 2), (2, 3), (3, 4)):
            w.writerow(["S1", rank, "TP0001.1", 2, "TA0001", ex, f"E{ex}"])
    return tx, fa, gtf, targets


@unittest.skipUnless(HAVE_DEPS, "primer3-py, Biopython and BLAST+ are required")
class TestPrimerDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        rng = random.Random(7)
        cls.tx, fa, gtf, targets = write_reference(cls.tmp.name, rng)
        cls.out = Path(cls.tmp.name) / "out"
        dp.main(["--targets", str(targets), "--transcripts", str(fa), "--gtf", str(gtf),
                 "--out-dir", str(cls.out), "--seed", "3", "--threads", "1"])
        with open(cls.out / "primer_spec.tsv", newline="") as fh:
            cls.spec = list(csv.DictReader(fh, delimiter="\t"))
        with open(cls.out / "primer_spec_key.tsv", newline="") as fh:
            cls.key = {r["target"]: r for r in csv.DictReader(fh, delimiter="\t")}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_spec_has_required_columns_and_three_blinded_targets(self):
        self.assertEqual(list(self.spec[0]), ["sample_id", "target", "fwd_seq", "rev_seq", "Tm", "amplicon_bp"])
        self.assertEqual(sorted(r["target"] for r in self.spec), ["A", "B", "C"])
        self.assertEqual(sorted(int(self.key[t]["metaranker_rank"]) for t in "ABC"), [1, 2, 3])

    def test_one_common_forward_primer_in_partner_exon(self):
        fwds = {r["fwd_seq"] for r in self.spec}
        self.assertEqual(len(fwds), 1)
        partner_exon2 = self.tx["TP0001"][200:400]
        self.assertIn(fwds.pop(), partner_exon2)

    def test_reverse_primer_binds_its_own_acceptor_exon_and_product_spans_junction(self):
        for r in self.spec:
            k = self.key[r["target"]]
            ex = int(k["acceptor"].rsplit(":E", 1)[1])
            acceptor = self.tx["TA0001"][(ex - 1) * 200:(ex - 1) * 200 + 150]
            rc = str(dp.Seq(r["rev_seq"]).reverse_complement())
            self.assertIn(rc, acceptor)
            self.assertGreaterEqual(int(k["fwd_dist_to_junction"]), 0)
            self.assertGreaterEqual(int(k["rev_dist_to_junction"]), 0)

    def test_thermodynamic_and_composition_limits(self):
        for t, k in self.key.items():
            self.assertTrue(80 <= int(k["amplicon_bp"]) <= 150)
            for col in ("fwd_tm", "rev_tm"):
                self.assertTrue(58.0 <= float(k[col]) <= 62.0)
            self.assertLessEqual(float(k["delta_tm"]), 2.0)
            for col in ("fwd_gc", "rev_gc"):
                self.assertTrue(35.0 <= float(k[col]) <= 65.0)
            for seq in (k["fwd_seq"], k["rev_seq"]):
                for base in "ACGT":
                    self.assertNotIn(base * 5, seq)

    def test_templates_are_partner_end_plus_acceptor_start(self):
        with open(self.out / "templates.fasta") as fh:
            recs = {r.id: str(r.seq) for r in dp.SeqIO.parse(fh, "fasta")}
        k = next(v for v in self.key.values() if v["metaranker_rank"] == "1")
        expected = self.tx["TP0001"][250:400] + self.tx["TA0001"][200:350]
        self.assertEqual(recs[f"S1|{k['target']}"], expected)


@unittest.skipUnless(HAVE_DEPS, "primer3-py, Biopython and BLAST+ are required")
class TestSpecificityLogic(unittest.TestCase):
    def test_offtarget_product_detected_when_both_primers_bind_one_transcript(self):
        sites = {"FWD": [("T1", "+", 100, 119)], "REV": [("T1", "-", 220, 201), ("T2", "-", 50, 31)]}
        self.assertEqual(dp.offtarget_products("FWD", "REV", sites), [("T1", 121)])

    def test_no_product_for_wrong_orientation_or_distance(self):
        sites = {"FWD": [("T1", "+", 500, 519)], "REV": [("T1", "-", 300, 281), ("T1", "-", 5000, 4981)]}
        self.assertEqual(dp.offtarget_products("FWD", "REV", sites), [])

    def test_tied_forward_primers_are_chosen_by_sequence_not_set_order(self):
        def pair(fwd, rev):
            return dp.Pair(fwd, rev, 60.0, 60.0, 120, 0.5, 0, 200)
        targets = []
        for rank, rev in ((1, "AGGTCAGTGGGATTGTAACA"), (2, "CAAACACTACTGCAGGATCC")):
            t = dp.Target(sample_id="S", rank=rank, row={})
            t.pairs = [pair("TGGCTCCTGTTTGAAATGAG", rev), pair("TCCTGTTTGAAATGAGCAGG", rev)]
            targets.append(t)
        chosen, status = dp.choose_primer_set(targets, sites={})
        self.assertEqual(status, "ok")
        self.assertEqual({p.fwd for p in chosen.values()}, {"TCCTGTTTGAAATGAGCAGG"})

    def test_missing_exon_is_reported_not_crashed(self):
        with self.assertRaises(ValueError):
            dp.build_template({"A": "ACGT" * 100, "B": "ACGT" * 100}, {"A": {1: 400}, "B": {1: 400}},
                              "A", 2, "B", 1)


if __name__ == "__main__":
    unittest.main()
