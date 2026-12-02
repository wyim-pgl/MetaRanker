#!/usr/bin/env python3
"""Independent in-silico PCR check of a primer specification table with ThermonucleotideBLAST.

design_primers.py screens primers with primer3 thermodynamics and BLAST+ sequence similarity.
This script re-checks the finished primer sets with ThermonucleotideBLAST (tntblast), which
predicts PCR products from duplex melting temperature and free energy (SantaLucia nearest-
neighbour parameters) instead of alignment scores. It runs three searches:

1. On-target: every assay against the expected fusion cDNA templates (templates.fasta).
   Each assay must amplify its own template at the designed amplicon length. Products on
   the other candidate templates of the same sample are listed as cross-template products.
2. Background: every assay against the whole transcriptome (e.g. GENCODE v46 transcripts).
   Any predicted product on a normal transcript, including products primed by one primer in
   both orientations, is an off-target product.
3. Multiplex: all primers of one sample in a single reaction (tntblast --plex) against the
   transcriptome, so that products from any primer combination within the set are caught.

Outputs (in --out-dir):
  tntblast_validation.tsv   one row per assay: on-target product and Tm, cross-template and
                            off-target products, multiplex off-target products, status
  tntblast_queries.tsv      tntblast query file (assay name, forward, reverse)
  raw/*.out                 verbose tntblast output of each search

Usage:
  python3 -B primers/validate_tntblast.py --spec out/primers/primer_spec.tsv \
      --templates out/primers/templates.fasta --background gencode.v46.transcripts.fa \
      --out-dir out/primers/tntblast [--min-tm 50] [--tntblast PATH]

--background accepts a FASTA file (plain FASTA is much faster than gzipped FASTA) or, if
tntblast was built with BLAST+ support, a BLAST nucleotide database prefix.
"""
import argparse
import csv
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def template_id(sample_id, target):
    """FASTA id written by design_primers.py for one sample/target template."""
    return re.sub(r"\s+", "_", f"{sample_id}|{target}")


def read_spec(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    need = ["sample_id", "target", "fwd_seq", "rev_seq", "amplicon_bp"]
    if not rows:
        raise ValueError("primer specification table is empty")
    missing = [c for c in need if c not in rows[0]]
    if missing:
        raise ValueError(f"primer specification table is missing columns: {', '.join(missing)}")
    return rows


def parse_tntblast(text):
    """Parse verbose tntblast output into a list of match dicts."""
    matches, m = [], None

    def close(cur):
        if cur and "amplicon length" in cur:
            cur["amplicon length"] = int(cur["amplicon length"])
            matches.append(cur)

    for line in text.splitlines():
        line = line.strip()
        if line.startswith("name = "):      # every match record starts with its assay name
            close(m)
            m = {"name": line.split(" = ", 1)[1]}
        elif m is None:
            continue
        elif line.startswith(">"):
            m.setdefault("target", line[1:].split()[0])
        elif " = " in line:
            k, v = line.split(" = ", 1)
            m[k.strip()] = v.strip()
    close(m)
    return matches


def run_tntblast(exe, queries, db, out, args, plex=False):
    cmd = [exe, "-i", str(queries), "-d", str(db), "-o", str(out),
           "-e", str(args.min_tm), "-l", str(args.max_amplicon),
           "-s", str(args.salt), "-t", str(args.primer_conc),
           "-m", "0", "-a", "F", "-M", "T", "-v", "F",
           "--single-primer-pcr", "T"]
    if plex:
        cmd += ["--plex", "T"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"tntblast failed ({proc.returncode}): {proc.stderr.strip()[:500]}")
    return parse_tntblast(Path(out).read_text()) if Path(out).exists() else []


def fmt_products(ms):
    return ";".join(f"{m['target']}:{m['amplicon length']}bp" for m in ms) or "none"


def validate(args):
    exe = args.tntblast or shutil.which("tntblast")
    if not exe:
        raise RuntimeError("tntblast not found; install ThermonucleotideBLAST (bioconda: tntblast) or pass --tntblast")
    spec = read_spec(args.spec)
    out = Path(args.out_dir)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    assays = {}
    for r in spec:
        name = safe_name(f"{r['sample_id']}__{r['target']}")
        assays[name] = r
    queries = out / "tntblast_queries.tsv"
    queries.write_text("".join(f"{n}\t{r['fwd_seq']}\t{r['rev_seq']}\n" for n, r in assays.items()))

    # 1) on-target templates
    on = defaultdict(list)
    for m in run_tntblast(exe, queries, args.templates, raw / "templates.out", args):
        on[m["name"]].append(m)

    # 2) background transcriptome, one assay at a time
    bg = defaultdict(list)
    if args.background:
        for m in run_tntblast(exe, queries, args.background, raw / "background.out", args):
            bg[m["name"]].append(m)

    # 3) multiplex per sample against the background
    plex = defaultdict(list)
    if args.background and not args.no_plex:
        by_sample = defaultdict(list)
        for n, r in assays.items():
            by_sample[r["sample_id"]].append((n, r))
        for sid, items in by_sample.items():
            q = raw / f"plex_{safe_name(sid)}.tsv"
            q.write_text("".join(f"{n}\t{r['fwd_seq']}\t{r['rev_seq']}\n" for n, r in items))
            plex[sid] = run_tntblast(exe, q, args.background, raw / f"plex_{safe_name(sid)}.out", args, plex=True)

    rows = []
    for n, r in assays.items():
        own = template_id(r["sample_id"], r["target"])
        own_hits = [m for m in on[n] if m.get("target") == own]
        cross = [m for m in on[n] if m.get("target") != own
                 and m.get("target", "").startswith(template_id(r["sample_id"], ""))]
        exp = int(r["amplicon_bp"])
        ok_len = any(m["amplicon length"] == exp for m in own_hits)
        best = max(own_hits, key=lambda m: float(m.get("forward primer tm", 0)), default=None)
        sample_plex = plex.get(r["sample_id"], [])
        status = []
        if not ok_len:
            status.append("no_on_target_product" if not own_hits else "on_target_length_mismatch")
        if bg[n]:
            status.append("offtarget_product")
        if sample_plex:
            status.append("multiplex_offtarget_product")
        rows.append({
            "sample_id": r["sample_id"],
            "target": r["target"],
            "expected_amplicon_bp": exp,
            "on_target_amplicon_bp": ";".join(str(m["amplicon length"]) for m in own_hits) or "none",
            "on_target_fwd_tm": f"{float(best['forward primer tm']):.1f}" if best else "NA",
            "on_target_rev_tm": f"{float(best['reverse primer tm']):.1f}" if best else "NA",
            "cross_template_products": fmt_products(cross),
            "n_offtarget_products": len(bg[n]),
            "offtarget_products": fmt_products(bg[n]) if args.background else "not_searched",
            "multiplex_offtarget_products": (fmt_products(sample_plex) if args.background and not args.no_plex
                                             else "not_searched"),
            "status": "pass" if not status else ",".join(status),
        })
    rows.sort(key=lambda x: (x["sample_id"], x["target"]))
    with open(out / "tntblast_validation.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n_pass = sum(r["status"] == "pass" for r in rows)
    print(f"tntblast: {n_pass}/{len(rows)} assays pass -> {out / 'tntblast_validation.tsv'}")
    return rows


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", type=Path, required=True, help="primer_spec.tsv from design_primers.py")
    ap.add_argument("--templates", type=Path, required=True, help="templates.fasta from design_primers.py")
    ap.add_argument("--background", help="transcriptome FASTA or BLAST DB prefix (omit to skip steps 2-3)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tntblast", help="path to the tntblast binary (default: from PATH)")
    ap.add_argument("--min-tm", type=float, default=45.0,
                    help="minimum primer-target Tm (C) for a binding site; below the 60 C annealing "
                         "temperature on purpose, so weak off-target priming is still reported")
    ap.add_argument("--max-amplicon", type=int, default=2000)
    ap.add_argument("--salt", type=float, default=0.05, help="monovalent salt (M)")
    ap.add_argument("--primer-conc", type=float, default=2.5e-7, help="primer strand concentration (M)")
    ap.add_argument("--no-plex", action="store_true", help="skip the per-sample multiplex search")
    return ap.parse_args(argv)


def main(argv=None):
    try:
        rows = validate(parse_args(argv))
    except (RuntimeError, ValueError) as exc:
        sys.exit(f"validate_tntblast.py: {exc}")
    return rows


if __name__ == "__main__":
    main()
