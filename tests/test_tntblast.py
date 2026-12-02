"""Tests for primers/validate_tntblast.py.

The parser tests always run. The end-to-end test needs ThermonucleotideBLAST: it uses
$TNTBLAST if set, otherwise `tntblast` from PATH, and is skipped when neither exists.
"""
import csv
import os
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "primers"))

import validate_tntblast as vt  # noqa: E402

TNTBLAST = os.environ.get("TNTBLAST") or shutil.which("tntblast")

SAMPLE_OUTPUT = """\
#####################################################################################
name = S1__A
forward primer = 5' ACGTACGTACGTACGTACGT 3'
reverse primer = 5' TTGGCCAATTGGCCAATTGG 3'
forward primer tm = 54.1
reverse primer tm = 53.2
amplicon range = 10 .. 129
amplicon length = 120
Forward primer is contained in the target plus strand (+)
>S1|A junction_after_nt=150
ACGT

name = S1__A
forward primer tm = 47.0
reverse primer tm = 46.5
amplicon length = 300
>ENST00000000001.1|ENSG|x|y|GENE-201|GENE|1000|
ACGT
"""


class TestParser(unittest.TestCase):
    def test_parses_every_match_record_including_unseparated_ones(self):
        ms = vt.parse_tntblast(SAMPLE_OUTPUT)
        self.assertEqual(len(ms), 2)
        self.assertEqual([m["amplicon length"] for m in ms], [120, 300])
        self.assertEqual(ms[0]["target"], "S1|A")
        self.assertEqual(ms[1]["target"], "ENST00000000001.1|ENSG|x|y|GENE-201|GENE|1000|")
        self.assertEqual(ms[1]["forward primer tm"], "47.0")

    def test_template_ids_match_design_primers_fasta_ids(self):
        self.assertEqual(vt.template_id("NSLC-0290 / X", "B"), "NSLC-0290_/_X|B")

    def test_missing_spec_column_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "spec.tsv"
            p.write_text("sample_id\ttarget\tfwd_seq\n S\tA\tACGT\n")
            with self.assertRaises(ValueError):
                vt.read_spec(p)


def rseq(rng, n):
    return "".join(rng.choice("ACGT") for _ in range(n))


def revcomp(s):
    return s[::-1].translate(str.maketrans("ACGT", "TGCA"))


@unittest.skipUnless(TNTBLAST, "ThermonucleotideBLAST (tntblast) not installed")
class TestEndToEnd(unittest.TestCase):
    def test_on_target_product_found_and_offtarget_transcript_flagged(self):
        rng = random.Random(11)
        fwd, rev_site = "TCCTGTTTGAAATGAGCAGG", "TGTTACAATCCCACTGACCT"   # 20-mers, ~50% GC
        rev = revcomp(rev_site)
        template = rseq(rng, 100) + fwd + rseq(rng, 60) + rev_site + rseq(rng, 100)
        expected = len(fwd) + 60 + len(rev_site)
        decoy = rseq(rng, 300) + fwd + rseq(rng, 150) + rev_site + rseq(rng, 300)   # normal transcript
        clean = rseq(rng, 2000)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "templates.fasta").write_text(f">S1|A junction_after_nt=150\n{template}\n")
            (tmp / "bg.fa").write_text(f">TDECOY.1|G|x|y|D-201|D|{len(decoy)}|\n{decoy}\n"
                                       f">TCLEAN.1|G|x|y|C-201|C|{len(clean)}|\n{clean}\n")
            with open(tmp / "spec.tsv", "w", newline="") as fh:
                w = csv.writer(fh, delimiter="\t", lineterminator="\n")
                w.writerow(["sample_id", "target", "fwd_seq", "rev_seq", "Tm", "amplicon_bp"])
                w.writerow(["S1", "A", fwd, rev, "60.0", expected])
            rows = vt.main(["--spec", str(tmp / "spec.tsv"), "--templates", str(tmp / "templates.fasta"),
                            "--background", str(tmp / "bg.fa"), "--out-dir", str(tmp / "out"),
                            "--tntblast", TNTBLAST])
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["on_target_amplicon_bp"], str(expected))
        self.assertEqual(r["n_offtarget_products"], 1)
        self.assertIn("TDECOY.1", r["offtarget_products"])
        self.assertIn("offtarget_product", r["status"])
        self.assertIn("TDECOY.1", r["multiplex_offtarget_products"])


if __name__ == "__main__":
    unittest.main()
