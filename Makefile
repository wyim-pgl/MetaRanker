PY ?= python3 -B

.PHONY: all candidates errors train zeroshot figures test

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
