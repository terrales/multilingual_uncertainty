"""Download publication data files from the Hugging Face dataset repository."""

from pathlib import Path

from huggingface_hub import hf_hub_download

from config import HF_DATASET_REPO, HF_DATASET_REVISION


def download_dataset_file(filename: str) -> Path:
    """Return a local cached path for one file in the published dataset."""
    if not HF_DATASET_REPO:
        raise RuntimeError(
            "Set HF_DATASET_REPO in config.py to the released dataset repository."
        )

    try:
        path = hf_hub_download(
            repo_id=HF_DATASET_REPO,
            filename=filename,
            repo_type="dataset",
            revision=HF_DATASET_REVISION,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not download '{filename}' from dataset "
            f"'{HF_DATASET_REPO}' at revision '{HF_DATASET_REVISION}'."
        ) from exc

    return Path(path)
