"""Shared configuration for the published multilingual uncertainty experiments.

Command-line arguments take precedence over these defaults. The experiment
scripts accept either a key from ``MODELS`` or a raw Hugging Face model ID/path.
"""

# Languages included in the multilingual benchmark experiments.
LANGUAGES = ["en", "fr", "de", "zh", "hi", "it", "ja"]

# Maximum number of benchmark examples loaded per language. Set to ``None``
# to load the complete available split.
MAX_SAMPLES_PER_LANGUAGE = 500

# Published model aliases. Use a raw Hugging Face ID/path for any other model.
MODELS = {
    "qwen-inst": "Qwen/Qwen2-1.5B-Instruct",
}

# Hugging Face dataset containing the annotation resources used by the scripts.
# Dataset containing the released annotation resources.
HF_DATASET_REPO = "terrales02/multilingual_uncertainty"
HF_DATASET_REVISION = "main"

# Number of in-context examples used by the hedge ICL condition.
ICL_N_SHOTS = 5

# Self-consistency sampling configuration.
MULTISAMPLING_N = 10
MULTISAMPLING_TEMPERATURE = 0.7

# Calibration configuration.
CONFIDENCE_BINS = 10
ECE_N_BINS = 10

# Default output location. Generated outputs are ignored by Git.
RESULTS_DIR = "results/"
