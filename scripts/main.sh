#!/usr/bin/env bash
set -euo pipefail

# Update model, dataset, language, and output settings before release.
python experiments/run_main_experiment.py \
  --model qwen-inst \
  --languages en fr de zh hi it ja \
  --n_eval_per_lang 100 \
  --n_icl_shots 5 \
  --seed 7
