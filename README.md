# MetaRanker

MetaRanker re-ranks candidate 3′-partner splice acceptors downstream of a DNA fusion breakpoint. It combines three sequence models (AlphaGenome, SpliceAI and Pangolin) with simple DNA-geometry features. For each fusion it returns a probability over all candidate acceptors and a flag (`defer_to_rna`) for calls that should be checked with RNA.

The model was trained and cross-validated on PCAWG fusions with matched RNA. It was then applied, without retraining, to six public CD74–ROS1 cases. Section 6 reports the results in full, including where MetaRanker does no better than simple baselines.

**Short version.** MetaRanker's gain in pooled Top-1 accuracy comes mainly from control fusions, where the RNA uses the next exon. In the harder case group (exon skipping or an alternative acceptor), its Top-1 accuracy (35.8%) is about the same as SpliceAI's top annotated acceptor (34.9%) and an unsupervised 3-model mean (34.9%). Its real advantage is Top-3 recall in that group (87.2–89.9%). On the six public ROS1 cases it gets 4 of 6 Top-1 calls right, against 5 of 6 for AlphaGenome alone, an "always exon 34" rule and a next in-frame exon rule.

## Contents

1. [Overview and motivation](#1-overview-and-motivation)
2. [How it works](#2-how-it-works)
3. [Installation](#3-installation)
4. [Quick start and reproducing every result](#4-quick-start-and-reproducing-every-result)
5. [Input format: scoring your own fusions](#5-input-format-scoring-your-own-fusions)
6. [Results](#6-results)
7. [Limitations](#7-limitations)
8. [Data provenance and licences](#8-data-provenance-and-licences)
9. [Citation](#9-citation)
10. [Licence](#10-licence)

## 1. Overview and motivation

When a structural variant joins two genes, the DNA breakpoint usually lies in an intron. The fusion transcript's 3′ partner exon is then chosen by splicing, not by the breakpoint itself. Usually this is the next annotated exon downstream of the breakpoint. Sometimes it is not: a later exon is used (exon skipping, often to restore the reading frame), or an unannotated (cryptic) acceptor is used instead. Which exon is joined decides the fusion protein's sequence, so predicting it from DNA alone is useful when RNA is not available.

In a PCAWG benchmark (492 fusions with matched RNA), single sequence models got the next-exon "control" fusions mostly right (86–91% Top-1). They often missed the "case" fusions, where RNA skipped the next exon or used another acceptor: Top-1 was 30.3% for AlphaGenome, 24.8% for SpliceAI and 16.5% for Pangolin (first acceptor ≥ 0.5). The three models were often right on different cases. Pooled, their top-3 lists contained the observed acceptor in 79.8% of cases. This suggested combining them with a learned ranker that also reports how uncertain it is.

MetaRanker is that ranker. It has two purposes:

- rank the candidate acceptors so the observed one is near the top;
- give a probability and an entropy that can be used to send uncertain cases to RNA confirmation.

## 2. How it works

### 2.1 Candidate pool

For each fusion window, the candidates are every acceptor at or downstream of the DNA breakpoint (within 30 kb) that comes from any of these sources:

- GENCODE-annotated acceptors in the window (hg19 GENCODE v19 for PCAWG);
- the top cryptic or unannotated acceptor sites reported by SpliceAI and by Pangolin;
- acceptors that AlphaGenome returns for the partner donor (human lung, `UBERON:0002048`, polyA+ and total RNA-seq splice-junction tracks, 1 Mb input).

PCAWG windows are 45,002 bp with the breakpoint at position 15,001. Public ROS1 constructs are 60,000 bp with the breakpoint at 30,000. The PCAWG pool has 12,291 candidates over 492 windows (median 25 per window, range 8–65). By construction it always contains the observed acceptor. A "full pool oracle" is therefore 100%, which is not a result.

### 2.2 Features

There are 39 features, all computed from DNA and precomputed model scores. None uses RNA. In particular, the RNA-derived `obs_inframe` field from PCAWG is never used. A test checks this.

| Feature | Meaning |
|---|---|
| `ag_polya_log1p` | log(1 + AlphaGenome lung polyA+ junction value) for this acceptor |
| `ag_polya_share_all` | that value divided by the sum over all acceptors returned for the donor (upstream ones included) |
| `ag_polya_share_down` | that value divided by the sum over downstream acceptors only |
| `ag_polya_rank_inv` | 1 / rank of the candidate among AlphaGenome polyA+ downstream acceptors (0 if not returned) |
| `ag_polya_is_top` | 1 if this is AlphaGenome's top downstream acceptor |
| `ag_polya_margin_to_top` | `ag_polya_share_down` minus the top downstream share (0 for the top acceptor, negative otherwise) |
| `ag_total_share_down` | as `ag_polya_share_down`, but for the lung total RNA-seq track |
| `ag_polya_minus_total` | `ag_polya_share_down` minus `ag_total_share_down` |
| `ag_donor_returned` | 1 if AlphaGenome returned any downstream acceptor for this donor (same for every candidate in the window) |
| `ag_donor_total_log1p` | log(1 + summed downstream polyA+ value) for the window |
| `sa_score` | SpliceAI acceptor score at the candidate (0 if not scored) |
| `sa_present` | 1 if the candidate is among the SpliceAI-scored sites (annotated or top sites) |
| `sa_rank_inv` | 1 / SpliceAI rank among the window's downstream candidates |
| `sa_is_first_ge_05` | 1 if this is the first acceptor downstream of the breakpoint with SpliceAI ≥ 0.5 |
| `sa_is_top_annot` | 1 if this is the annotated acceptor with the highest SpliceAI score |
| `sa_max_upstream` | highest SpliceAI score among candidates between the breakpoint and this candidate |
| `sa_delta_upstream` | `sa_score − sa_max_upstream` |
| `pa_p_splice` | Pangolin maximum splice probability at the candidate |
| `pa_usage` | Pangolin maximum splice-site usage at the candidate |
| `pa_present` | 1 if the candidate is among the Pangolin-scored sites |
| `pa_rank_inv` | 1 / Pangolin rank among the window's downstream candidates |
| `pa_is_first_ge_05` | 1 if this is the first acceptor downstream with Pangolin ≥ 0.5 |
| `pa_is_top_annot` | 1 if this is the annotated acceptor with the highest Pangolin score |
| `pa_max_upstream` | highest Pangolin score among candidates between the breakpoint and this one |
| `pa_delta_upstream` | `pa_p_splice − pa_max_upstream` |
| `n_models_top1` | number of models (0–3) whose primary rule picks this candidate (AlphaGenome top, SpliceAI first ≥ 0.5, Pangolin first ≥ 0.5) |
| `n_models_top_score` | number of models for which this candidate has the highest score in the window |
| `n_models_strong` | number of models with a strong signal here (AlphaGenome share ≥ 0.10, SpliceAI ≥ 0.5, Pangolin ≥ 0.5) |
| `mean_score_3m` | mean of (`ag_polya_share_down`, `sa_score`, `pa_p_splice`) |
| `max_score_3m` | maximum of the same three scores |
| `min_score_3m` | minimum of the same three scores |
| `std_score_3m` | population standard deviation of the same three scores |
| `log1p_dist_from_bkpt` | log(1 + distance in bp from the DNA breakpoint to the candidate) |
| `is_annotated` | 1 if the candidate is an annotated acceptor |
| `is_first_annot_downstream` | 1 if it is the first annotated acceptor downstream of the breakpoint (the "next exon") |
| `annot_order_inv` | 1 / order among annotated downstream acceptors (1 for the next exon, 1/2 for the one after, 0 if unannotated) |
| `n_annot_upstream` | number of annotated acceptors between the breakpoint and this candidate |
| `is_bkpt_lt_50bp` | 1 if the candidate is ≤ 50 bp from the breakpoint |
| `is_bkpt_lt_100bp` | 1 if the candidate is ≤ 100 bp from the breakpoint |

A sensitivity model (`MetaRanker_Linear_WithFrame`) adds three DNA-only reading-frame indicators: `dna_frame_known`, `dna_next_exon_out_of_frame` and `dna_next_exon_in_frame`. They change pooled Top-1 by one window (408 → 409 of 492) and are not part of the released model.

### 2.3 Models

- **MetaRanker-Linear (released model).** A listwise softmax ranker. Within each window, candidate scores `x·w` are turned into probabilities with a softmax. Weights minimise the mean negative log-probability of the observed acceptor plus an L2 penalty (L-BFGS-B). Features are standardised with training-fold means and SDs. The L2 strength is chosen from {0.1, 1, 5, 20} by inner 3-fold grouped CV. The final model (`results/final_linear_model.json`) is refit on all 492 windows. It stores feature names, scaler means/scales and weights, so it can be applied with a few lines of NumPy.
- **MetaRanker-GBDT.** scikit-learn `HistGradientBoostingClassifier` (150 iterations, learning rate 0.05; depth, L2 and minimum leaf size tuned by inner grouped CV over two settings). It is trained on candidate rows; its decision values are softmax-normalised within each window. It is reported in cross-validation only and is not released as a scoring model.

**Cross-validation.** The design is 5-fold `StratifiedGroupKFold`, stratified by case/control. Groups are connected components of a graph that links each patient (`wgs_aliquot_id`) to each gene pair (`fusion_id`): 263 components. No patient and no gene pair appears in both training and test folds (asserted in code and tested). Confidence intervals are 2,000-replicate cluster bootstraps over components. Paired comparisons use exact McNemar tests with Holm correction.

### 2.4 Abstention rule

For each window, MetaRanker reports the top-1 probability `p1` and the Shannon entropy `H` (bits) of the candidate distribution:

```
defer_to_rna = 1  if  p1 < 0.75  or  H > 1.00 bits
```

These thresholds were chosen after looking at the PCAWG results. They were not pre-registered (see Limitations). `results/calibration_abstention.tsv` gives the full coverage–accuracy curve when calls are kept in order of `p1` or of `−H`.

## 3. Installation

Python 3.10 or newer. The committed results were produced with Python 3.12.15 and the versions pinned in `requirements.txt` (NumPy 2.5.4, SciPy 1.18.0, scikit-learn 1.9.1, Matplotlib 3.11.2).

```bash
git clone https://github.com/wyim-pgl/MetaRanker.git MetaRanker
cd MetaRanker
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

No GPU, network access or AlphaGenome API key is needed. All model outputs used here are precomputed and shipped in `data/`.

The optional primer-design step (§5.1) also needs `pip install -r requirements-primers.txt` (primer3-py 2.4.0, Biopython 1.88) and NCBI BLAST+ (`blastn`, `makeblastdb`; tested with 2.12.0) on `PATH`.

## 4. Quick start and reproducing every result

```bash
make all     # error decomposition, CV training, zero-shot ROS1, both figures (about 1 minute)
make test    # 22 unit tests; 9 primer-design tests skip without primer3-py, Biopython and BLAST+, and 1 skips without tntblast
```

Individual steps:

| Command | Reads | Writes |
|---|---|---|
| `python3 -B build_candidates.py` (optional, `make candidates`) | `data/pcawg_upstream/` | `data/pcawg_candidates.tsv.gz`, `results/candidate_pool_summary.tsv` |
| `python3 -B error_decomposition.py` | `data/pcawg_upstream/` | `results/sv_sensitivity.tsv`, `retained_intron_distance.tsv`, `frame_rescue_analysis.tsv`, `error_taxonomy.tsv`, `topk_oracle_summary.tsv` |
| `python3 -B train_evaluate_ranker.py` | `data/pcawg_candidates.tsv.gz`, AlphaGenome per-window eval table | `results/cv_performance.tsv`, `mcnemar_tests.tsv`, `feature_weights.tsv`, `calibration_abstention.tsv`, `defer_gate_pcawg.tsv`, `pcawg_oof_predictions.tsv.gz`, `final_linear_model.json` |
| `python3 -B zeroshot_ros1.py` | `data/ros1_public_*.tsv`, `results/final_linear_model.json` | `results/ros1_public_zeroshot.tsv`, `ros1_public_zeroshot_summary.tsv` |
| `make figures` | `results/*.tsv` (copied into each figure's `input/`) | `figures/*/fig_*.{png,pdf,svg}` |

Every script takes `--help`. Input and output paths can be changed with CLI arguments; defaults are relative to the repository.

Each figure folder holds its own `input/` tables, `draw.py`, `style.py` and the PNG, PDF and SVG outputs. Running `python3 -B draw.py` inside the folder redraws the figure from that folder alone.

**Reproducibility.** On the pinned environment, `build_candidates.py` and `error_decomposition.py` reproduce their committed tables byte for byte, and `train_evaluate_ranker.py` reproduces `cv_performance.tsv` exactly (checked by `tests/`). An earlier run of the same code with a different scikit-learn build gave GBDT one fewer correct control window (371 instead of 372 of 383; pooled 408 instead of 409). Linear-model results matched to four decimals. If you use other library versions, expect GBDT numbers to move by about one window.

## 5. Input format: scoring your own fusions

To score your own fusions, compute the 39 features for each candidate acceptor and run:

```bash
python3 -B score_candidates.py --candidates my_candidates.tsv --out-prefix out/my_fusions
```

The candidate table is tab-separated (plain or `.gz`) with one row per candidate:

| Column | Type | Required | Description |
|---|---|---|---|
| `window_id` | string | yes | Fusion identifier; all candidates of one fusion share it |
| `pos0` | integer | yes | Candidate acceptor position, 0-based, in any coordinate frame that is consistent within a window. Used to break ties (upstream first). |
| `candidate_label` | string | no | Readable label such as `E34` or `altE3` (default `pos0=<pos0>`) |
| 39 feature columns | numeric | yes | Exactly the names in `results/final_linear_model.json` → `features`, defined in §2.2 |

Further columns are ignored. Missing feature columns or non-finite values raise an error. `data/ros1_public_candidates.tsv` is a worked example of this format. `data/pcawg_candidates.tsv.gz` follows the same schema plus training columns (`y`, `group`, `category`, `cv_group`, `wgs_aliquot_id`, `fusion_id`, `is_next_exon`, `ag_polya_val`, `dist_from_bkpt` and the three `dna_*` frame columns).

Outputs:

- `<prefix>.windows.tsv`: `window_id`, `n_candidates`, `meta_top1`, `meta_top1_pos0`, `meta_top1_prob`, `meta_entropy_bits`, `defer_to_rna`, `meta_top3`;
- `<prefix>.candidates.tsv`: `window_id`, `pos0`, `candidate_label`, `meta_prob`, `meta_rank`.

Points to watch when computing features for new data:

- Build the pool as in §2.1. Features such as ranks, shares, `annot_order_inv` and `n_annot_upstream` depend on which candidates are in the pool.
- Use the same AlphaGenome tracks (lung `UBERON:0002048` polyA+ and total RNA-seq junctions, 1 Mb context), SpliceAI and Pangolin scores as the training data. Other tissues or model versions are a distribution shift.
- `zeroshot_ros1.py` and `build_candidates.py` show the feature code for hg38 60 kb constructs and hg19 45 kb windows respectively.

### 5.1 Primer design for the top-3 junctions (optional)

`primers/design_primers.py` turns MetaRanker's top-3 candidate junctions per sample into a blinded RT-qPCR primer specification table. The idea is that RNA confirmation tests only the few junctions MetaRanker leaves open, rather than the whole partner–ROS1 region.

How it works:

1. **Templates (Biopython).** For each candidate, take the last 150 nt of the 5′ partner donor exon and the first 150 nt of the candidate 3′ acceptor exon from the GENCODE v46 transcript cDNA, using exon lengths from the GENCODE v46 GTF. Join them into the expected fusion cDNA (`templates.fasta`). If an acceptor exon is shorter than 150 nt, the template continues into the next exon, as in mature mRNA.
2. **Primer search (primer3-py).** Place one forward primer common to all three targets in the partner segment, and one reverse primer per target in its acceptor segment, so that every product spans the junction. Default limits suit fragmented FFPE RNA:
   - amplicon 80–150 bp;
   - Tm 58–62 °C, with pair ΔTm ≤ 2 °C;
   - primer GC 35–65%;
   - no homopolymer run longer than 4 (this excludes runs such as the TTTTT stretch and low-GC start of ROS1 exon 34);
   - primer3 thermodynamic limits on hairpins and on self- and pair dimers.

   Reverse primers within one sample are also checked against each other for dimers (Tm ≤ 45 °C) and joint products, so the set can be multiplexed.
3. **Specificity (BLAST+ `blastn-short`).** Every primer is aligned to all GENCODE v46 transcripts. A binding site is a hit whose 3′ end is aligned, with at most 3 mismatches in total. A pair is rejected if any annotated transcript has forward- and reverse-oriented binding sites in PCR orientation within 2 kb. This covers wild-type ROS1, the normal partner transcript, and anything else, including near-matches at the junction. The next-best primer3 candidate is then tried.

Outputs, in `--out-dir`:

| File | Content |
|---|---|
| `primer_spec.tsv` | Bench sheet: `sample_id`, `target` (A/B/C), `fwd_seq`, `rev_seq`, `Tm` (lower of the pair's two Tm values, °C), `amplicon_bp` |
| `primer_spec_key.tsv` | Unblinded key: letter → MetaRanker rank, partner and acceptor exons, both Tm values, ΔTm, GC, distance of each primer from the junction, primer3 penalty, number of transcripts each primer binds, off-target products, cross-target products, status |
| `templates.fasta` | Expected fusion cDNA per sample and letter (junction after nt 150) |
| `design_log.tsv` | Pass/fail reason per target |

**Blinding.** The letters A/B/C are a random permutation within each sample (`--seed` makes it reproducible), so the bench sheet does not reveal which target MetaRanker ranked first. Keep `primer_spec_key.tsv` away from the people running and reading the assay until results are recorded.

**Cross-target products.** A reverse primer in exon N also primes a fusion joined to an upstream exon, because that cDNA continues into exon N. For example, the E34 reverse primer gives a 332 bp product on an E33-joined fusion. These products are longer than the 80–150 bp target amplicons. They are listed in the key (`cross_target_products`) rather than rejected; interpret them by product size or melt curve.

Usage:

```bash
# 1) top-3 MetaRanker calls -> target table (labels mapped to GENCODE v46 transcript exons)
python3 -B primers/make_targets.py --windows results/ros1_public_zeroshot.tsv \
    --label-map primers/ros1_label_map_gencode_v46.tsv \
    --partner-transcript ENST00000009530.13 --partner-exon 6 --out targets.tsv
# 2) templates, primer3 search, BLAST check, blinded TSV
python3 -B primers/design_primers.py --targets targets.tsv \
    --transcripts gencode.v46.transcripts.fa.gz --gtf gencode.v46.annotation.gtf.gz \
    --out-dir out/primers --seed 20261202
```

The same two steps run with `make primers TRANSCRIPTS=... GTF=...`. The GENCODE v46 files are not shipped; download them from the [GENCODE release 46 page](https://www.gencodegenes.org/human/release_46.html). The first run builds a BLAST database of the transcripts in `out/primers/blastdb/`, which takes about 3 minutes. A prebuilt database can be passed with `--blast-db`.

Target table columns: `sample_id`, `rank` (1–3), `partner_transcript`, `partner_exon`, `acceptor_transcript`, `acceptor_exon`, and optionally `acceptor_label`. All targets of a sample must share one partner donor exon.

The label map links ROS1 labels to transcripts: `E1`–`E43` to ROS1-202 `ENST00000368508.7` (same exons as RefSeq `NM_002944.3`), and `altE3` to exon 3 of ROS1-203 `ENST00000403284.2`. CD74 exon 6 of `NM_001025159.3` is exon 6 of `ENST00000009530.13`. Unannotated (cryptic) candidates have no transcript template; `make_targets.py` skips them and reports them.

**Example run.** `primers/examples/public_ros1_output/` holds the result for the six public cases (`--seed 20261202`). All 18 targets passed, with no off-target transcript product. In every sample the forward primer sits in CD74 exon 6 and is shared by all three targets. Every primer Tm is 59.9–60.2 °C (pair ΔTm ≤ 0.3 °C), and amplicons are 85–150 bp.

#### Independent check with ThermonucleotideBLAST (optional)

`primers/validate_tntblast.py` re-checks the finished primer sets with [ThermonucleotideBLAST](https://github.com/jgans/thermonucleotideBLAST) (`tntblast` 2.66). tntblast predicts PCR products from primer–target melting temperature and free energy (SantaLucia nearest-neighbour model), not from alignment scores, so it is an independent check on the BLAST+ step. It runs three searches:

1. **On-target.** Every assay is searched against `templates.fasta`. It must give a product on its own template at the designed amplicon length. Products on the other candidate templates of the same sample are listed (`cross_template_products`).
2. **Background.** Every assay is searched against the whole transcriptome (GENCODE v46 transcripts). Any predicted product on a normal transcript fails the assay; this includes products primed by a single primer in both orientations (`--single-primer-pcr T`).
3. **Multiplex.** All primers of one sample are searched together in a single reaction (`--plex T`) against the transcriptome, so that products from any primer combination within the set are caught.

```bash
zcat gencode.v46.transcripts.fa.gz > gencode.v46.transcripts.fa     # tntblast is very slow on gzipped FASTA
python3 -B primers/validate_tntblast.py --spec out/primers/primer_spec.tsv \
    --templates out/primers/templates.fasta --background gencode.v46.transcripts.fa \
    --out-dir out/primers/tntblast            # or: make primers-validate BACKGROUND=...
```

Defaults:

- **`--min-tm 45`.** A binding site is counted down to a primer–target Tm of 45 °C. This is deliberately well below the on-target Tm, so weak priming is still reported.
- **Reaction conditions:** 2 kb maximum product, 0.05 M Na⁺, 250 nM primer.
- **Tm scale.** tntblast has no Mg²⁺ correction, so its Tm values are about 6 °C lower than primer3's for the same primer (about 54 °C instead of 60 °C). Compare tntblast Tm values only with each other.

Output: `tntblast_validation.tsv`, with one row per assay. Columns are the expected and found on-target amplicon, the on-target Tm of each primer, cross-template products, off-target products, multiplex off-target products and status. The raw tntblast reports are kept in `raw/`. Install with `conda install -c bioconda tntblast`; the bioconda package is called `tntblast`, not `thermonucleotideblast`. Pass `--tntblast PATH` if the binary is not on `PATH`.

**Example.** `primers/examples/public_ros1_output/tntblast/` holds the result for the six-case example, run against the full GENCODE v46 transcriptome (about 3 minutes on 12 threads).

- All 18 assays produced their designed amplicon on their own template (85–150 bp; on-target primer Tm 53.9–54.2 °C on the tntblast scale).
- No off-target product was found, either per assay or in the per-sample multiplex searches.
- The only cross-template products are the expected E35-primer products on E34-joined templates (203 bp), because exon 34 is shorter than the 150 nt template flank.
- As a positive control for the background search, a CD74-internal primer pair returned products on CD74 transcripts in the same database.

These primers are computational designs only. They have not been tested in the laboratory.

## 6. Results

All numbers below come from `results/` and are regenerated by `make all`. Case = RNA did not use the next exon (n = 109); control = RNA used the next annotated exon (n = 383). Percentages are Top-1 unless stated otherwise.

### 6.1 Error decomposition of the single models (PCAWG)

![PCAWG error decomposition](figures/fig_error_decomposition/fig_error_decomposition.png)

- **SV orientation and window.** AlphaGenome (1 Mb) is much less accurate when the SV orientation is incompatible with sense 5′→3′ transcription: controls 54.2% (13/24) and cases 8.3% (1/12), against 93.3% and 33.0% when compatible (`sv_sensitivity.tsv`).
- **Short retained introns.** Exon-skip cases have a breakpoint ≤ 50 bp from the next exon much more often than controls: 6/65 (9.2%) against 1/383 (0.26%), odds ratio 38.8, Fisher P = 4.7 × 10⁻⁵ (`retained_intron_distance.tsv`).
- **Frame rescue.** In the 11 cases where the next exon is out of frame and RNA skipped to an in-frame exon, AlphaGenome and SpliceAI chose the out-of-frame next exon in 6/11 cases and Pangolin in 8/11 (`frame_rescue_analysis.tsv`).
- **Complementarity.** The union of the three models' top-3 lists contains the observed acceptor in 79.8% (87/109) of cases (`topk_oracle_summary.tsv`).

### 6.2 Cross-validated ranking performance (PCAWG, n = 492)

![MetaRanker results](figures/fig_meta_ranker/fig_meta_ranker.png)

Top-1 accuracy with cluster-bootstrap 95% CI (`cv_performance.tsv`):

| System | Case (n=109) | Control (n=383) | Pooled (n=492) | Prevalence-weighted* |
|---|---:|---:|---:|---:|
| AlphaGenome 1 Mb, official top downstream | 30.3% (33) [22.1–39.3] | 90.9% (348) | 77.4% (381) | 84.5% |
| SpliceAI, first ≥ 0.5 | 24.8% (27) | 90.6% (347) | 76.0% (374) | 83.7% |
| SpliceAI, top annotated | 34.9% (38) [27.0–43.5] | 44.1% (169) | 42.1% (207) | 43.2% |
| Pangolin, first ≥ 0.5 | 16.5% (18) | 85.9% (329) | 70.5% (347) | — |
| Unsupervised 3-model mean | 34.9% (38) [26.3–44.5] | 92.2% (353) | 79.5% (391) | 86.2% |
| **MetaRanker-Linear** | **35.8% (39) [27.0–44.2]** | 96.3% (369) | 82.9% (408) [79.4–86.3] | 90.0% |
| MetaRanker-GBDT | 33.9% (37) [25.2–42.4] | 97.1% (372) | 83.1% (409) [79.6–86.5] | 90.5% |

\* Reweighted to the PCAWG-wide ratio of next-exon to other fusions (1,306 : 153).

What this table shows:

- **Case Top-1 is not improved in any meaningful way.** MetaRanker-Linear gets 39/109 cases right, against 38/109 for both SpliceAI's top annotated acceptor and the unsupervised 3-model mean. The paired McNemar tests on cases are 15 vs 14 and 7 vs 6 discordant windows (P = 1). Against official AlphaGenome the case difference is 8 vs 2 (P = 0.11, Holm P = 0.88).
- **The pooled gain comes from controls.** Against AlphaGenome, pooled Top-1 rises from 381 to 408 correct (+27 windows; 31 vs 4 discordant, exact McNemar P = 3.5 × 10⁻⁶, Holm P = 2.3 × 10⁻⁵). Of those +27, 21 are controls and 6 are cases. Against the 3-model mean the gain is +17 windows (16 controls, 1 case; Holm P = 0.006).
- **Top-3 recall in cases is where MetaRanker helps.** Case Top-3 is 87.2% for Linear [80.6–93.0] and 89.9% for GBDT [84.1–95.3], against 72.5% for AlphaGenome, 68.8% for SpliceAI top annotated and 66.1% for the 3-model mean. It is also above the 79.8% three-model top-3 union. Pooled Top-3 is 97.0% (Linear) and 97.8% (GBDT).
- **Calibration.** Expected calibration error of the top-1 probability (10 bins) is 0.035 pooled for Linear and 0.099 for GBDT. Within cases it is poor: 0.37 for Linear and 0.51 for GBDT. In cases, the models are overconfident.

### 6.3 Abstention

Keeping only the most confident calls, ranked by MetaRanker-Linear's `p1` (`calibration_abstention.tsv`):

| Coverage kept | Pooled Top-1 | Control Top-1 | Case Top-1 |
|---:|---:|---:|---:|
| 100% | 82.9% | 96.3% | 35.8% |
| 90% | 87.4% | 98.8% | 36.7% |
| 80% | 89.1% | 99.7% | 37.9% |
| 70% | 90.4% | 99.6% | 35.5% |
| 60% | 90.5% | 99.6% | 33.8% |
| 50% | 91.5% | 99.5% | 33.3% |

Each column ranks within its own group. Pooled accuracy rises mostly because uncertain calls are enriched for cases: at 80% pooled coverage, 46 of the 98 deferred windows are cases. Within cases, confidence does not separate right from wrong calls, so case accuracy stays flat at about 33–38%.

The fixed gate (`p1 < 0.75` or `H > 1 bit`) applied to the out-of-fold PCAWG predictions (`defer_gate_pcawg.tsv`) defers 160 of 492 windows (63 cases, 97 controls). The 332 kept calls are 90.4% correct (controls 285/286; cases 15/46). Among cases, kept calls are no more accurate than deferred ones (32.6% vs 38.1%).

### 6.4 Zero-shot application to public CD74–ROS1 cases (hg38)

The PCAWG-trained Linear model was applied without retraining to six public CD74–ROS1 tumours whose 3′ ROS1 acceptor is known from RNA. Each case was rebuilt as a 60 kb hg38 construct. Exon numbers follow ROS1 RefSeq `NM_002944.3`; `altE3` is the alternative exon 3 of transcript ROS1-203. Per-case values are in `ros1_public_zeroshot.tsv`.

| Case | ROS1 breakpoint | Observed (RNA) | MetaRanker top-1 (p1, H bits) | Top-3 hit | Defer | AlphaGenome | Next in-frame rule |
|---|---|---|---|:-:|:-:|---|---|
| TCGA-64-1680 | intron 33 | E34 | E34 (0.888, 0.81) | yes | no | E34 | E34 |
| GSE40419 S39 | intron 33 | E34 | E34 (0.879, 0.86) | yes | no | E34 | E34 |
| TCGA-86-8278 | intron 32 | E34 | E34 (0.657, 1.67) | yes | yes | E34 | E34 |
| MSK P-0024572 | intron 32 | E34 | E34 (0.672, 1.84) | yes | yes | E34 | E34 |
| MSK P-0040577 | intron 32 | E34 | **altE3** (0.753, 1.49) | yes | yes | E34 | E34 |
| NSLC-0290 / HOKO-0115 | intron 28 | E32 | **E31** (0.487, 2.44) | no | yes | E31 | E29 |

Summary (`ros1_public_zeroshot_summary.tsv`):

| System | Top-1 (of 6) | Top-3 (of 6) |
|---|---:|---:|
| MetaRanker-Linear | 4 | 5 |
| AlphaGenome alone (lung polyA+, top downstream) | 5 | 6 |
| SpliceAI first ≥ 0.5 | 4 | — |
| Pangolin first ≥ 0.5 | 4 | — |
| Always E34 | 5 | — |
| Next in-frame exon rule | 5 | — |
| Next exon rule | 2 | — |

- **Top-1 is where MetaRanker is not better.** AlphaGenome alone, "always E34" and the next in-frame exon rule each get 5/6. MetaRanker gets 4/6: it puts `altE3` first for P-0040577, following SpliceAI. On Top-3, AlphaGenome alone (6/6) also beats MetaRanker (5/6).
- **The gate defers every intron-32 case** (3/3) and the intron-28 case, and keeps both intron-33 cases. The two wrong top-1 calls are both deferred. The gate also defers two correct intron-32 calls, so this behaviour amounts to "intron 32 is ambiguous" rather than identifying wrong calls. With six cases, none of this is statistically meaningful.
- No model puts E32 first for the intron-28 case. AlphaGenome alone ranks it second; MetaRanker leaves it out of its top 3 (E31, E30, E29). This case also has the highest entropy (2.44 bits).

## 7. Limitations

- **Small case set.** Only 109 PCAWG case windows (263 grouped components in total) drive the hard part of the problem. Case Top-1 CIs span about 17 points, so differences of a few windows between methods cannot be resolved.
- **Training cohort.** PCAWG is hg19/GENCODE v19 and pan-cancer. Its fusion calls and "observed" acceptors come from consortium RNA callers that favour annotated exons. The ROS1 application uses hg38 and RefSeq exon numbering. Six public ROS1 cases cannot validate transfer.
- **AlphaGenome is an API model.** Its outputs here come from one tissue (lung) and one model version accessed through Google DeepMind's API. Reproducing the features for new fusions needs API access, and results may change if the model is updated.
- **No prospective validation.** All numbers are retrospective cross-validation or retrospective zero-shot application to published cases.
- **Post hoc abstention thresholds.** The `p1 < 0.75` / `H > 1 bit` gate was chosen after seeing the PCAWG results and was then applied to ROS1. Within PCAWG cases it does not separate correct from incorrect calls (§6.3).
- **Top-3 vs Top-1.** The main benefit is a short list of three candidates that usually contains the right acceptor. MetaRanker does not reliably pick the right one, and it should not be used as a single-answer predictor for skip or alternative-acceptor fusions.
- **Calibration.** Probabilities are reasonably calibrated pooled but overconfident within cases (ECE 0.37–0.51).
- **Public-case caveats.** For TCGA-86-8278 and GSE40419 S39 the genomic breakpoint is inferred from RNA split reads, not DNA. NSLC-0290-T01 (DNA) and NSLC-HOKO-0115 (RNA) are linked as the probable same tumour by breakpoint proximity (2–6 nt), not by a shared specimen identifier. The MSK breakpoints come from panel DNA (hg19, lifted to hg38).

## 8. Data provenance and licences

### PCAWG training data

`data/pcawg_upstream/` holds derived benchmark tables. They include window metadata, SV orientation, next and observed acceptor positions, SpliceAI and Pangolin site scores, and AlphaGenome lung junction predictions for each construct. `data/pcawg_candidates.tsv.gz` is the candidate table built from them. They were produced by a separate, unpublished PCAWG benchmark pipeline from the PCAWG open-tier consensus SV calls and RNA-based fusion calls:

- Calabrese C, et al. Genomic basis for RNA alterations in cancer. *Nature* 578, 129–136 (2020). DOI: [10.1038/s41586-020-1970-0](https://doi.org/10.1038/s41586-020-1970-0)
- ICGC/TCGA Pan-Cancer Analysis of Whole Genomes Consortium. Pan-cancer analysis of whole genomes. *Nature* 578, 82–93 (2020). DOI: [10.1038/s41586-020-1969-6](https://doi.org/10.1038/s41586-020-1969-6)

The tables contain PCAWG open-tier identifiers (`wgs_aliquot_id`, `fusion_id`) and no clinical data. Use of PCAWG data is subject to the ICGC/PCAWG data access terms.

`build_candidates.py` and `error_decomposition.py` read the files below. In the upstream pipeline they are plain TSVs; here they are gzipped, and the per-construct AlphaGenome `donor_alternatives.tsv` files are concatenated into one table:

| File in `data/pcawg_upstream/` | Content |
|---|---|
| `pcawg_benchmark_candidates.with_sv5.tsv.gz` | per-fusion PCAWG metadata (genes, strands, SV breakends, next/observed exon, frame) |
| `pcawg_windows.tsv.gz` | 45,002 bp window definitions |
| `alphagenome/construct_table.tsv.gz` | 1 Mb AlphaGenome construct definitions |
| `alphagenome/alphagenome_pcawg_eval_per_window.tsv.gz` | AlphaGenome per-window top downstream acceptor (official baseline) |
| `alphagenome/donor_alternatives_lung.tsv.gz` | AlphaGenome predicted junction values from the partner donor (lung polyA+ and total RNA-seq) |
| `results/spliceai_pcawg_{site_scores,top_sites,eval_per_window}.tsv.gz` | SpliceAI 1.3.1 acceptor scores and per-window rule calls |
| `results/pangolin_pcawg_{site_scores,top_sites,eval_per_window}.tsv.gz` | Pangolin acceptor scores and per-window rule calls |

Raw sequence model input/output arrays are not included.

### Sequence models

- **AlphaGenome**: Avsec Ž, et al. *Nature* (2026). DOI: [10.1038/s41586-025-10014-0](https://doi.org/10.1038/s41586-025-10014-0). Predictions were obtained through the AlphaGenome API. The repository includes AlphaGenome-derived values (junction values in `donor_alternatives_lung.tsv.gz` and derived features in the candidate tables) so that the results can be reproduced without API access. Use of these values remains subject to Google DeepMind's AlphaGenome terms of use; new predictions require your own AlphaGenome API access.
- **SpliceAI** 1.3.1: Jaganathan K, et al. *Cell* 176, 535–548 (2019). DOI: [10.1016/j.cell.2018.12.015](https://doi.org/10.1016/j.cell.2018.12.015). SpliceAI is distributed by Illumina under its own licence terms; only scores computed with it are included here.
- **Pangolin**: Zeng T, Li YI. *Genome Biology* 23, 103 (2022). DOI: [10.1186/s13059-022-02664-4](https://doi.org/10.1186/s13059-022-02664-4). Only scores computed with it are included here; see the Pangolin repository for its licence.

### Primer-design tools and reference

- Primer3 / primer3-py: Untergasser A, et al. *Nucleic Acids Res* 40, e115 (2012). DOI: [10.1093/nar/gks596](https://doi.org/10.1093/nar/gks596) (GPL-2.0)
- BLAST+: Camacho C, et al. *BMC Bioinformatics* 10, 421 (2009). DOI: [10.1186/1471-2105-10-421](https://doi.org/10.1186/1471-2105-10-421) (public domain)
- ThermonucleotideBLAST: Gans JD, Wolinsky M. *Nucleic Acids Res* 36, e74 (2008). DOI: [10.1093/nar/gkn301](https://doi.org/10.1093/nar/gkn301) (see the repository for its licence)
- Biopython: Cock PJA, et al. *Bioinformatics* 25, 1422–1423 (2009). DOI: [10.1093/bioinformatics/btp163](https://doi.org/10.1093/bioinformatics/btp163)
- GENCODE release 46 (transcripts and annotation): Frankish A, et al. *Nucleic Acids Res* (GENCODE). Not redistributed; downloaded by the user.

These tools are called or imported at run time and are not redistributed.

### Public ROS1 cases

`data/ros1_public_cases.tsv` and `data/ros1_public_candidates.tsv` contain only published, public information: breakpoint-derived features and the observed acceptor. There are no clinical or outcome data.

| Case | DNA breakpoint source | Observed acceptor source |
|---|---|---|
| TCGA-64-1680 | PCAWG consensus SV (Calabrese 2020, above) | TCGA TumorFusions, Hu X, et al. *Nucleic Acids Res* 46, D1144–D1149 (2018), DOI: [10.1093/nar/gkx1018](https://doi.org/10.1093/nar/gkx1018); Gao Q, et al. *Cell Rep* 23, 227–238 (2018), DOI: [10.1016/j.celrep.2018.03.050](https://doi.org/10.1016/j.celrep.2018.03.050) |
| TCGA-86-8278 | RNA split read (CD74 intron 6 → ROS1 intron 32), Zhao et al. Table S7 | Hu et al. 2018 (above) |
| NSLC-0290-T01 / NSLC-HOKO-0115 | Sherlock-Lung WGS, Yang et al., *medRxiv* (2025), DOI: [10.1101/2025.09.09.25335109](https://doi.org/10.1101/2025.09.09.25335109) | Zhao et al., *Cancer Discovery* (2025), DOI: [10.1158/2159-8290.CD-25-0581](https://doi.org/10.1158/2159-8290.CD-25-0581); Table S7, DOI: [10.1158/2159-8290.31443435](https://doi.org/10.1158/2159-8290.31443435) |
| MSK P-0024572-T01-IM6, P-0040577-T01-IM6 | MSK-IMPACT panel DNA, MSK-CHORD via cBioPortal (`msk_chord_2024`); Jee J, et al. *Nature* (2024), DOI: [10.1038/s41586-024-08167-5](https://doi.org/10.1038/s41586-024-08167-5) | Archer RNA fusion call in the same study |
| GSE40419 S39 (GSM993681) | RNA split reads (CD74 intron 6 → ROS1 intron 33) | Seo J-S, et al. *Genome Res* 22, 2109–2119 (2012), DOI: [10.1101/gr.145144.112](https://doi.org/10.1101/gr.145144.112); GEO GSE40419 |

## 9. Citation

If you use MetaRanker, please cite this repository and the data and model sources in §8:

```bibtex
@software{metaranker_2026,
  title  = {MetaRanker: probabilistic re-ranking of 3' partner splice acceptors after DNA fusion breakpoints},
  author = {Choi, Jene},
  year   = {2026},
  url    = {https://github.com/wyim-pgl/MetaRanker},
  note   = {Copyright (c) 2026 Jene Choi, M.D., Department of Pathology, AMC Cancer Institute. MIT License.}
}
```

## 10. Licence

The code is released under the MIT License (see [`LICENSE`](LICENSE)). Copyright (c) 2026 Jene Choi, M.D., Department of Pathology, AMC Cancer Institute.

The MIT License covers the code in this repository. Data in `data/` and values derived from PCAWG, AlphaGenome, SpliceAI, Pangolin and the public ROS1 sources remain subject to their original terms (§8).
