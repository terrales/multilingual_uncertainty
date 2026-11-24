# Internal, Verbalised, and Perceived Confidence in Multilingual LLMs

Code for the main experiments on multilingual confidence elicitation and calibration in multiple-choice question answering.

Paper: *Internal, Verbalised, and Perceived Confidence in Multilingual LLMs* — Alessandra Terranova, Alexandra Birch, and Björn Ross.

- GitHub: [terrales/multilingual_uncertainty](https://github.com/terrales/multilingual_uncertainty)
- Dataset: [terrales02/multilingual_uncertainty](https://huggingface.co/datasets/terrales02/multilingual_uncertainty)

Please cite the paper and the code repository when using these materials.

## What this repository contains

- confidence elicitation through answer logits, verbalised confidence, verbalised distributions, and multisampling;
- calibration metrics including ECE, AUROC, and Brier score;
- uncertainty-expression mapping utilities;
- inference and evaluation scripts.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Most experiments require access to Hugging Face models and datasets. 

## Main experiment

Run a small test:

```bash
python experiments/run_main_experiment.py \
  --model model-alias \
  --languages en fr de zh hi it ja \
  --n_eval_per_lang 2 \
  --n_icl_shots 5
```

For a full run, increase `--n_eval_per_lang` and set an explicit output directory if supported by the selected experiment script. Outputs should be stored outside the source tree or under an ignored `results/` directory.

The main runner downloads `annotation_details.csv` from the Hugging Face dataset. Its item IDs identify annotated examples for exclusion and its expressions provide hedge-mapper targets; ICL examples are reconstructed by joining those IDs to GlobalMMLU rows.

The hedge-expression distribution channels use the similarity-mapper configuration defined in `config.py` as `SIMILARITY_MAPPER_CONFIG`.

The code is configured for `terrales02/multilingual_uncertainty`. Evaluation is run on `CohereLabs/Global-MMLU-Lite`.

## Separate inference and evaluation

To generate prediction artifacts without computing metrics:

```bash
python experiments/experiments_inference.py \
  --model qwen-inst \
  --languages en fr de zh hi it ja \
  --n_eval_per_lang 100
```

To evaluate a saved inference payload without running model inference again:

```bash
python experiments/experiments_evaluation.py \
  --inference_path results/<run>/raw_outputs_with_logits.json
```

The evaluation-only script retains the mapper-evaluation dependencies needed to reproduce its optional similarity/encoder/LLM mapper paths. These are not used by the main end-to-end runner unless explicitly requested.

## Dataset

The final human-annotation resource is distributed separately. See the dataset card in `../huggingface_dataset/README.md` for its intended files, schema, provenance, and release checklist.

