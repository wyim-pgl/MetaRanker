#!/usr/bin/env python3
"""Design junction-spanning RT-qPCR primers for MetaRanker's top-3 candidate fusion junctions.

For each sample, MetaRanker's (up to) three most likely partner-donor -> 3' acceptor junctions
are turned into a blinded primer specification table in three steps:

1. Templates (Biopython). From transcript cDNA (GENCODE v46 transcript FASTA) and exon structure
   (GENCODE v46 GTF), join the last FLANK nt of the 5' partner donor exon with the first FLANK nt
   of each candidate 3' acceptor exon (default 150 + 150 nt), and write the expected fusion
   cDNA templates to FASTA.
2. Primer search (primer3-py). One forward primer common to all targets is placed in the partner
   segment, and one reverse primer per target in its acceptor segment, so every product spans
   the junction. Defaults for fragmented FFPE RNA: amplicon 80-150 bp, Tm 58-62 C with pair
   delta-Tm <= 2 C, primer GC 35-65 %, no homopolymer run longer than 4 (e.g. TTTTT), and
   primer3 thermodynamic limits on hairpins, self- and hetero-dimers. Cross-dimers between the
   common forward primer and every chosen reverse primer, and among reverse primers, are also
   checked so that the set can be multiplexed.
3. Specificity (BLAST+ blastn-short). Every primer is aligned to the whole transcriptome.
   A primer pair is rejected if any annotated transcript (wild-type ROS1, the normal partner
   transcript, or anything else) could yield a product: a forward-oriented and a
   reverse-oriented binding site whose 3' ends are aligned with <= MAX_MM mismatches, lying in
   PCR orientation within MAX_OFFTARGET_BP. Self-pairs (fwd/fwd, rev/rev) are checked too.

Outputs (in --out-dir):
  primer_spec.tsv        blinded: sample_id, target (A/B/C), fwd_seq, rev_seq, Tm, amplicon_bp
  primer_spec_key.tsv    unblinded key: letter -> MetaRanker rank, junction, Tm, GC, checks.
                         `cross_target_products` lists longer products a pair would also give
                         on another candidate fusion (e.g. an E34 reverse primer also primes an
                         E33-joined fusion, whose cDNA continues into E34); these differ in size
                         and are reported, not rejected.
  templates.fasta        expected fusion cDNA per sample and blinded target letter
  design_log.tsv         one row per sample/target with pass/fail reasons

The A/B/C letters are a random permutation per sample, so the lab sheet does not reveal which
target MetaRanker ranked first. Keep primer_spec_key.tsv away from the bench team until results
are recorded.

Input target table (TSV, one row per candidate junction):
  sample_id, rank (1-3), partner_transcript, partner_exon, acceptor_transcript, acceptor_exon,
  acceptor_label (optional, e.g. E34)
Transcript IDs may be given with or without the version suffix; exon numbers follow the GTF
`exon_number` of that transcript.

Usage:
  python3 -B primers/design_primers.py --targets targets.tsv \
      --transcripts gencode.v46.transcripts.fa.gz --gtf gencode.v46.annotation.gtf.gz \
      --out-dir out/primers [--blast-db DBPREFIX] [--seed 1]
"""
import argparse
import csv
import gzip
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

try:
    import primer3
    from Bio import SeqIO
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord
except ImportError as exc:  # pragma: no cover - exercised only without the optional deps
    sys.exit(f"design_primers.py needs primer3-py and biopython ({exc}); "
             "install with: pip install -r requirements-primers.txt")

FLANK = 150
LETTERS = "ABC"
MAX_MM = 3                 # mismatches tolerated for a BLAST hit to count as a binding site
MAX_OFFTARGET_BP = 2000    # largest off-target product considered amplifiable
DIMER_TM_MAX = 45.0        # cross-dimer Tm limit (C) between primers in one set

PRIMER3_GLOBAL = {
    "PRIMER_TASK": "generic",
    "PRIMER_PICK_LEFT_PRIMER": 1,
    "PRIMER_PICK_RIGHT_PRIMER": 1,
    "PRIMER_PICK_INTERNAL_OLIGO": 0,
    "PRIMER_PRODUCT_SIZE_RANGE": [[80, 150]],
    "PRIMER_OPT_SIZE": 20,
    "PRIMER_MIN_SIZE": 18,
    "PRIMER_MAX_SIZE": 25,
    "PRIMER_OPT_TM": 60.0,
    "PRIMER_MIN_TM": 58.0,
    "PRIMER_MAX_TM": 62.0,
    "PRIMER_PAIR_MAX_DIFF_TM": 2.0,
    "PRIMER_MIN_GC": 35.0,
    "PRIMER_MAX_GC": 65.0,
    "PRIMER_MAX_POLY_X": 4,
    "PRIMER_MAX_NS_ACCEPTED": 0,
    "PRIMER_MAX_HAIRPIN_TH": 47.0,
    "PRIMER_MAX_SELF_ANY_TH": 45.0,
    "PRIMER_MAX_SELF_END_TH": 35.0,
    "PRIMER_PAIR_MAX_COMPL_ANY_TH": 45.0,
    "PRIMER_PAIR_MAX_COMPL_END_TH": 35.0,
    "PRIMER_MAX_END_STABILITY": 9.0,
    "PRIMER_SALT_MONOVALENT": 50.0,
    "PRIMER_SALT_DIVALENT": 3.0,
    "PRIMER_DNTP_CONC": 0.8,
    "PRIMER_DNA_CONC": 250.0,
    "PRIMER_NUM_RETURN": 300,
}


# --------------------------------------------------------------------------- primer3 shims
def _p3(name_new, name_old):
    fn = getattr(primer3, name_new, None) or getattr(primer3, name_old, None)
    if fn is None:
        fn = getattr(primer3.bindings, name_new, None) or getattr(primer3.bindings, name_old)
    return fn


design_primers = _p3("design_primers", "designPrimers")
calc_heterodimer = _p3("calc_heterodimer", "calcHeterodimer")


def gc_percent(seq):
    seq = seq.upper()
    return 100.0 * (seq.count("G") + seq.count("C")) / len(seq)


# --------------------------------------------------------------------------- inputs
def strip_version(tid):
    return tid.split(".")[0]


def open_text(path):
    path = Path(path)
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def read_targets(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    need = ["sample_id", "rank", "partner_transcript", "partner_exon", "acceptor_transcript", "acceptor_exon"]
    if not rows:
        raise ValueError("target table is empty")
    missing = [c for c in need if c not in rows[0]]
    if missing:
        raise ValueError(f"target table is missing columns: {', '.join(missing)}")
    by_sample = defaultdict(list)
    for r in rows:
        by_sample[r["sample_id"]].append(r)
    for sid, rs in by_sample.items():
        if len(rs) > len(LETTERS):
            raise ValueError(f"{sid}: {len(rs)} targets; at most {len(LETTERS)} are supported")
        if len({r["partner_transcript"] + ":" + r["partner_exon"] for r in rs}) != 1:
            raise ValueError(f"{sid}: all targets of a sample must share one partner donor exon")
        ranks = sorted(int(r["rank"]) for r in rs)
        if len(set(ranks)) != len(ranks):
            raise ValueError(f"{sid}: duplicate ranks {ranks}")
    return by_sample


def read_exon_lengths(gtf_path, wanted):
    """Return {unversioned transcript id: {exon_number: (order, length)}} for wanted transcripts."""
    exons = defaultdict(dict)
    tid_re = re.compile(r'transcript_id "([^"]+)"')
    num_re = re.compile(r'exon_number "?(\d+)"?')
    with open_text(gtf_path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "exon":
                continue
            m = tid_re.search(f[8])
            if not m or strip_version(m.group(1)) not in wanted:
                continue
            n = int(num_re.search(f[8]).group(1))
            exons[strip_version(m.group(1))][n] = int(f[4]) - int(f[3]) + 1
    return exons


def read_transcripts(fasta_path, wanted):
    seqs = {}
    with open_text(fasta_path) as fh:
        for rec in SeqIO.parse(fh, "fasta"):
            tid = strip_version(rec.id.split("|")[0])
            if tid in wanted:
                seqs[tid] = str(rec.seq).upper()
    return seqs


def exon_start_in_transcript(exon_lens, exon_number):
    """0-based transcript offset of the first base of exon `exon_number` (exons numbered 5'->3')."""
    return sum(exon_lens[n] for n in sorted(exon_lens) if n < exon_number)


def build_template(seqs, exons, partner_tid, partner_exon, acc_tid, acc_exon, flank=FLANK):
    """Return (template, junction_index) or raise ValueError with the reason."""
    p, a = strip_version(partner_tid), strip_version(acc_tid)
    for tid in (p, a):
        if tid not in seqs:
            raise ValueError(f"transcript {tid} not in transcript FASTA")
        if tid not in exons:
            raise ValueError(f"transcript {tid} not in GTF")
    pe, ae = int(partner_exon), int(acc_exon)
    if pe not in exons[p]:
        raise ValueError(f"{p} has no exon {pe}")
    if ae not in exons[a]:
        raise ValueError(f"{a} has no exon {ae}")
    if sum(exons[p].values()) != len(seqs[p]) or sum(exons[a].values()) != len(seqs[a]):
        raise ValueError("GTF exon lengths do not match transcript FASTA length (annotation release mismatch?)")
    donor_end = exon_start_in_transcript(exons[p], pe) + exons[p][pe]
    acc_start = exon_start_in_transcript(exons[a], ae)
    left = seqs[p][max(0, donor_end - flank):donor_end]
    right = seqs[a][acc_start:acc_start + flank]
    if len(left) < 60 or len(right) < 60:
        raise ValueError(f"flank too short (partner {len(left)} nt, acceptor {len(right)} nt)")
    return left + right, len(left)


def extended_template(seqs, exons, partner_tid, partner_exon, acc_tid, acc_exon, flank=FLANK):
    """Partner flank + the whole acceptor transcript from the acceptor exon to its 3' end."""
    p, a = strip_version(partner_tid), strip_version(acc_tid)
    donor_end = exon_start_in_transcript(exons[p], int(partner_exon)) + exons[p][int(partner_exon)]
    acc_start = exon_start_in_transcript(exons[a], int(acc_exon))
    return seqs[p][max(0, donor_end - flank):donor_end] + seqs[a][acc_start:]


def revcomp(seq):
    return str(Seq(seq).reverse_complement())


def cross_target_products(pair, own_rank, targets):
    """Exact-match products of `pair` on the other candidate fusions' full downstream cDNA."""
    hits = []
    rc = revcomp(pair.rev)
    for t in targets:
        if t.rank == own_rank or not t.extended:
            continue
        f, r = t.extended.find(pair.fwd), t.extended.find(rc)
        if f >= 0 and r > f:
            hits.append((t.rank, r + len(rc) - f))
    return hits


# --------------------------------------------------------------------------- primer search
@dataclass
class Pair:
    fwd: str
    rev: str
    fwd_tm: float
    rev_tm: float
    amplicon_bp: int
    penalty: float
    fwd_pos: int
    rev_pos: int


@dataclass
class Target:
    sample_id: str
    rank: int
    row: dict
    template: str = ""
    extended: str = ""
    junction: int = 0
    pairs: list = field(default_factory=list)
    status: str = "pending"


def primer3_pairs(template, junction, global_args=PRIMER3_GLOBAL):
    seq_args = {
        "SEQUENCE_ID": "t",
        "SEQUENCE_TEMPLATE": template,
        # left primer entirely within the partner segment, right primer within the acceptor
        "SEQUENCE_PRIMER_PAIR_OK_REGION_LIST": [[0, junction, junction, len(template) - junction]],
    }
    res = design_primers(seq_args, global_args)
    pairs = []
    for i in range(res.get("PRIMER_PAIR_NUM_RETURNED", 0)):
        pairs.append(Pair(
            fwd=res[f"PRIMER_LEFT_{i}_SEQUENCE"],
            rev=res[f"PRIMER_RIGHT_{i}_SEQUENCE"],
            fwd_tm=res[f"PRIMER_LEFT_{i}_TM"],
            rev_tm=res[f"PRIMER_RIGHT_{i}_TM"],
            amplicon_bp=res[f"PRIMER_PAIR_{i}_PRODUCT_SIZE"],
            penalty=res[f"PRIMER_PAIR_{i}_PENALTY"],
            fwd_pos=res[f"PRIMER_LEFT_{i}"][0],
            rev_pos=res[f"PRIMER_RIGHT_{i}"][0],
        ))
    return pairs


def dimer_tm(a, b):
    r = calc_heterodimer(a, b, mv_conc=50.0, dv_conc=3.0, dntp_conc=0.8, dna_conc=250.0)
    return r.tm if r.structure_found else 0.0


# --------------------------------------------------------------------------- BLAST
def ensure_blast_db(transcripts_fasta, out_dir, blast_db=None):
    if blast_db:
        return str(blast_db)
    if not shutil.which("makeblastdb"):
        raise RuntimeError("makeblastdb not found on PATH (install BLAST+) or pass --blast-db")
    db_dir = Path(out_dir) / "blastdb"
    db_dir.mkdir(parents=True, exist_ok=True)
    prefix = db_dir / "transcripts"
    if not Path(f"{prefix}.nsq").exists() and not Path(f"{prefix}.00.nsq").exists():
        plain = db_dir / "transcripts.fa"
        with open_text(transcripts_fasta) as src, open(plain, "w") as dst:
            for line in src:
                dst.write(line.split("|")[0] + "\n" if line.startswith(">") else line)
        subprocess.run(["makeblastdb", "-in", str(plain), "-dbtype", "nucl", "-out", str(prefix)],
                       check=True, stdout=subprocess.DEVNULL)
        plain.unlink()
    return str(prefix)


def blast_binding_sites(primers, blast_db, threads=2):
    """Return {primer: [(subject, strand, five_prime_pos, three_prime_pos)]} for 3'-anchored hits."""
    if not shutil.which("blastn"):
        raise RuntimeError("blastn not found on PATH (install BLAST+)")
    sites = {p: [] for p in primers}
    with tempfile.TemporaryDirectory() as tmp:
        q = Path(tmp) / "q.fa"
        q.write_text("".join(f">{p}\n{p}\n" for p in primers))
        cmd = ["blastn", "-task", "blastn-short", "-query", str(q), "-db", blast_db,
               "-word_size", "7", "-evalue", "1000", "-dust", "no", "-soft_masking", "false",
               "-max_target_seqs", "5000", "-num_threads", str(threads),
               "-outfmt", "6 qseqid sseqid qstart qend sstart send mismatch gapopen qlen"]
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    for line in out.splitlines():
        q, s, qs, qe, ss, se, mm, go, ql = line.split("\t")
        qs, qe, ss, se, mm, go, ql = map(int, (qs, qe, ss, se, mm, go, ql))
        if qe != ql:                       # 3' end must be aligned to prime extension
            continue
        if mm + go + (qs - 1) > MAX_MM:    # total mismatches incl. unaligned 5' bases
            continue
        strand = "+" if se >= ss else "-"
        # 5' end of the primer projected onto the subject
        five = ss - (qs - 1) if strand == "+" else ss + (qs - 1)
        sites[q].append((s, strand, five, se))
    return sites


def offtarget_products(fwd, rev, sites, max_bp=MAX_OFFTARGET_BP):
    """List (subject, size) of products any two primers of the pair could make on one transcript."""
    by_subj = defaultdict(lambda: {"+": [], "-": []})
    for primer in {fwd, rev}:
        for s, strand, five, _ in sites.get(primer, []):
            by_subj[s][strand].append(five)
    products = []
    for s, d in by_subj.items():
        for f5 in d["+"]:
            for r5 in d["-"]:
                size = r5 - f5 + 1
                if 0 < size <= max_bp:
                    products.append((s, size))
    return products


# --------------------------------------------------------------------------- selection
def choose_primer_set(targets, sites):
    """Pick one common forward and one reverse per target; return {rank: Pair} or reasons."""
    designable = [t for t in targets if t.pairs]
    if not designable:
        return {}, "no target has primer3 candidates"
    fwd_sets = [{p.fwd for p in t.pairs} for t in designable]
    common = set.intersection(*fwd_sets)
    if not common:
        return {}, "no forward primer shared by all designable targets"

    def best_cost(fwd):
        return sum(min(p.penalty for p in t.pairs if p.fwd == fwd) for t in designable)

    last_reason = "no specific primer set found"
    # ties broken by sequence so the choice does not depend on set (hash) order
    for fwd in sorted(common, key=lambda f: (round(best_cost(f), 6), f)):
        chosen = {}
        for t in sorted(designable, key=lambda x: x.rank):
            for p in sorted((p for p in t.pairs if p.fwd == fwd), key=lambda x: (round(x.penalty, 6), x.rev)):
                if offtarget_products(p.fwd, p.rev, sites):
                    last_reason = "off-target transcript product"
                    continue
                if any(dimer_tm(p.rev, q.rev) > DIMER_TM_MAX or offtarget_products(p.rev, q.rev, sites)
                       for q in chosen.values()):
                    last_reason = "reverse/reverse dimer or product"
                    continue
                chosen[t.rank] = p
                break
            else:
                break
        if len(chosen) == len(designable):
            return chosen, "ok"
    return {}, last_reason


# --------------------------------------------------------------------------- main
def write_tsv(path, rows, fields):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(args):
    by_sample = read_targets(args.targets)
    wanted = set()
    for rows in by_sample.values():
        for r in rows:
            wanted.add(strip_version(r["partner_transcript"]))
            wanted.add(strip_version(r["acceptor_transcript"]))
    exons = read_exon_lengths(args.gtf, wanted)
    seqs = read_transcripts(args.transcripts, wanted)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    all_targets = {}
    for sid, rows in by_sample.items():
        ts = []
        for r in sorted(rows, key=lambda x: int(x["rank"])):
            t = Target(sample_id=sid, rank=int(r["rank"]), row=r)
            try:
                t.template, t.junction = build_template(
                    seqs, exons, r["partner_transcript"], r["partner_exon"],
                    r["acceptor_transcript"], r["acceptor_exon"], args.flank)
                t.extended = extended_template(
                    seqs, exons, r["partner_transcript"], r["partner_exon"],
                    r["acceptor_transcript"], r["acceptor_exon"], args.flank)
                t.pairs = primer3_pairs(t.template, t.junction)
                t.status = "candidates" if t.pairs else "primer3_no_pair"
            except ValueError as exc:
                t.status = f"template_error: {exc}"
            ts.append(t)
        all_targets[sid] = ts

    primers = sorted({x for ts in all_targets.values() for t in ts for p in t.pairs for x in (p.fwd, p.rev)})
    sites = blast_binding_sites(primers, ensure_blast_db(args.transcripts, out, args.blast_db),
                                args.threads) if primers else {}

    spec, key, log, records = [], [], [], []
    for sid, ts in all_targets.items():
        chosen, reason = choose_primer_set(ts, sites)
        letters = list(LETTERS[:len(ts)])
        rng.shuffle(letters)
        for t, letter in zip(ts, letters):
            r = t.row
            label = r.get("acceptor_label") or f"{r['acceptor_transcript']}:E{r['acceptor_exon']}"
            p = chosen.get(t.rank)
            status = "pass" if p else (t.status if not t.status.startswith("candidates") else reason)
            log.append({"sample_id": sid, "target": letter, "status": status,
                        "n_primer3_pairs": len(t.pairs)})
            if t.template:
                records.append(SeqRecord(Seq(t.template), id=re.sub(r"\s+", "_", f"{sid}|{letter}"),
                                         description=f"junction_after_nt={t.junction}"))
            if not p:
                key.append({"sample_id": sid, "target": letter, "metaranker_rank": t.rank,
                            "acceptor_label": label, "status": status})
                continue
            tm_pair = min(p.fwd_tm, p.rev_tm)
            spec.append({"sample_id": sid, "target": letter, "fwd_seq": p.fwd, "rev_seq": p.rev,
                         "Tm": f"{tm_pair:.1f}", "amplicon_bp": p.amplicon_bp})
            letter_of = dict(zip((x.rank for x in ts), letters))
            cross = cross_target_products(p, t.rank, ts)
            fwd_sites = len({s for s, *_ in sites.get(p.fwd, [])})
            rev_sites = len({s for s, *_ in sites.get(p.rev, [])})
            key.append({
                "sample_id": sid, "target": letter, "metaranker_rank": t.rank,
                "partner": f"{r['partner_transcript']}:E{r['partner_exon']}",
                "acceptor_label": label,
                "acceptor": f"{r['acceptor_transcript']}:E{r['acceptor_exon']}",
                "fwd_seq": p.fwd, "rev_seq": p.rev,
                "fwd_tm": f"{p.fwd_tm:.2f}", "rev_tm": f"{p.rev_tm:.2f}",
                "delta_tm": f"{abs(p.fwd_tm - p.rev_tm):.2f}",
                "fwd_gc": f"{gc_percent(p.fwd):.1f}", "rev_gc": f"{gc_percent(p.rev):.1f}",
                "amplicon_bp": p.amplicon_bp,
                "fwd_dist_to_junction": t.junction - (p.fwd_pos + len(p.fwd)),
                "rev_dist_to_junction": p.rev_pos - len(p.rev) + 1 - t.junction,
                "primer3_pair_penalty": f"{p.penalty:.3f}",
                "fwd_transcripts_bound": fwd_sites, "rev_transcripts_bound": rev_sites,
                "offtarget_products": 0,
                "cross_target_products": ";".join(f"{letter_of[rk]}:{bp}bp" for rk, bp in cross) or "none",
                "status": "pass",
            })
    spec.sort(key=lambda x: (x["sample_id"], x["target"]))
    key.sort(key=lambda x: (x["sample_id"], x["target"]))
    log.sort(key=lambda x: (x["sample_id"], x["target"]))
    write_tsv(out / "primer_spec.tsv", spec, ["sample_id", "target", "fwd_seq", "rev_seq", "Tm", "amplicon_bp"])
    key_fields = ["sample_id", "target", "metaranker_rank", "partner", "acceptor_label", "acceptor",
                  "fwd_seq", "rev_seq", "fwd_tm", "rev_tm", "delta_tm", "fwd_gc", "rev_gc", "amplicon_bp",
                  "fwd_dist_to_junction", "rev_dist_to_junction", "primer3_pair_penalty",
                  "fwd_transcripts_bound", "rev_transcripts_bound", "offtarget_products",
                  "cross_target_products", "status"]
    write_tsv(out / "primer_spec_key.tsv", [{k: r.get(k, "NA") for k in key_fields} for r in key], key_fields)
    write_tsv(out / "design_log.tsv", log, ["sample_id", "target", "status", "n_primer3_pairs"])
    with open(out / "templates.fasta", "w") as fh:
        SeqIO.write(records, fh, "fasta")
    n_pass = len(spec)
    n_all = sum(len(ts) for ts in all_targets.values())
    print(f"Designed {n_pass}/{n_all} targets across {len(all_targets)} samples -> {out / 'primer_spec.tsv'}")
    return spec, key, log


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", type=Path, required=True, help="target table (see module docstring)")
    ap.add_argument("--transcripts", type=Path, required=True, help="GENCODE transcript FASTA (.fa or .fa.gz)")
    ap.add_argument("--gtf", type=Path, required=True, help="GENCODE annotation GTF (.gtf or .gtf.gz), same release")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--blast-db", help="existing BLAST nucleotide DB prefix of the transcript FASTA")
    ap.add_argument("--flank", type=int, default=FLANK, help="nt taken on each side of the junction")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed for the A/B/C blinding permutation (default: random each run)")
    ap.add_argument("--threads", type=int, default=2)
    return ap.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
