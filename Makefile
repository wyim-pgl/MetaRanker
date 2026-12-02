PY ?= python3 -B

.PHONY: all candidates errors train zeroshot figures test primers primers-validate

# Reproduce every result table and figure from the files in data/.
all: errors train zeroshot figures

# Optional: rebuild data/pcawg_candidates.tsv.gz from data/pcawg_upstream/.
candidates:
	$(PY) build_candidates.py

errors:
	$(PY) error_decomposition.py

train:
	$(PY) train_evaluate_ranker.py

zeroshot: train
	$(PY) zeroshot_ros1.py

figures:
	cp results/sv_sensitivity.tsv results/retained_intron_distance.tsv results/frame_rescue_analysis.tsv \
	   results/error_taxonomy.tsv results/topk_oracle_summary.tsv figures/fig_error_decomposition/input/
	cd figures/fig_error_decomposition && $(PY) draw.py
	cp results/cv_performance.tsv results/feature_weights.tsv results/calibration_abstention.tsv \
	   results/ros1_public_zeroshot.tsv results/ros1_public_zeroshot_summary.tsv figures/fig_meta_ranker/input/
	cd figures/fig_meta_ranker && $(PY) draw.py

test:
	$(PY) -m unittest discover -s tests -v

# Optional primer design for the public ROS1 examples. Needs requirements-primers.txt, BLAST+
# and GENCODE v46 files: make primers TRANSCRIPTS=gencode.v46.transcripts.fa.gz GTF=gencode.v46.annotation.gtf.gz
primers:
	$(PY) primers/make_targets.py --windows results/ros1_public_zeroshot.tsv \
	   --label-map primers/ros1_label_map_gencode_v46.tsv \
	   --partner-transcript ENST00000009530.13 --partner-exon 6 --out primers/examples/public_ros1_targets.tsv
	$(PY) primers/design_primers.py --targets primers/examples/public_ros1_targets.tsv \
	   --transcripts $(TRANSCRIPTS) --gtf $(GTF) --out-dir out/primers --seed 20261202

# Optional ThermonucleotideBLAST check of the designed primers (needs tntblast on PATH and an
# uncompressed transcript FASTA): make primers-validate BACKGROUND=gencode.v46.transcripts.fa
primers-validate:
	$(PY) primers/validate_tntblast.py --spec out/primers/primer_spec.tsv \
	   --templates out/primers/templates.fasta --background $(BACKGROUND) --out-dir out/primers/tntblast
