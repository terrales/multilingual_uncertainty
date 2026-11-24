"""
mappers/encoder.py

Finetuned encoder mapper (e.g., XLM-R) for uncertainty -> (mean, std).
Predicts two regression outputs and converts to Beta params.
"""

from __future__ import annotations

import csv
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from mappers.mask_answer import mask_expression, row_choices
from mappers.similarity import mean_std_to_alpha_beta, row_to_targets


class _RegressionDataset(Dataset):
    def __init__(self, encodings: Dict[str, List[int]], labels: np.ndarray):
        self.encodings = encodings
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


@dataclass
class EncoderMapperConfig:
    model_name: str = "xlm-roberta-base"
    output_dir: str = "mappers/checkpoints/encoder_mapper"
    max_length: int = 192
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_train_epochs: int = 8
    weight_decay: float = 0.01
    eval_ratio: float = 0.2
    seed: int = 7
    mask_letters: bool = True
    mask_choices: bool = False
    save_artifacts: bool = True


class EncoderMapper:
    def __init__(
        self,
        config: Optional[EncoderMapperConfig] = None,
        *,
        tokenizer=None,
        model=None,
    ):
        self.config = config or EncoderMapperConfig()
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(self.config.model_name)
        self.model = model or AutoModelForSequenceClassification.from_pretrained(
            self.config.model_name,
            num_labels=2,
            problem_type="regression",
        )

    def _prep_text(self, row_or_text, choices: Optional[Iterable[str]] = None) -> str:
        if isinstance(row_or_text, dict):
            text = str(row_or_text.get("LLM_Answer", ""))
            if choices is None:
                choices = row_choices(row_or_text)
        else:
            text = str(row_or_text)
        return mask_expression(
            text,
            mask_letters=self.config.mask_letters,
            mask_choices=self.config.mask_choices,
            choices=choices,
        )

    def _build_dataset(self, rows: Sequence[Dict[str, str]]) -> _RegressionDataset:
        texts = [self._prep_text(r) for r in rows]
        labels = np.array([row_to_targets(r) for r in rows], dtype=np.float32)
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.config.max_length,
        )
        return _RegressionDataset(encodings, labels)

    def fit(self, rows: Sequence[Dict[str, str]]) -> Dict[str, float]:
        rows = list(rows)
        labels = [str(r.get("Certainty_Level", "")).strip().lower() for r in rows]
        try:
            train_rows, eval_rows = train_test_split(
                rows,
                test_size=self.config.eval_ratio,
                random_state=self.config.seed,
                stratify=labels,
            )
        except ValueError as exc:
            msg = str(exc).lower()
            if "least populated class" in msg or "test_size" in msg:
                train_rows, eval_rows = train_test_split(
                    rows,
                    test_size=self.config.eval_ratio,
                    random_state=self.config.seed,
                    stratify=None,
                )
            else:
                raise

        train_ds = self._build_dataset(train_rows)
        eval_ds = self._build_dataset(eval_rows)

        ta_params = inspect.signature(TrainingArguments.__init__).parameters
        eval_key = "evaluation_strategy" if "evaluation_strategy" in ta_params else "eval_strategy"
        args_kwargs = dict(
            output_dir=self.config.output_dir,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            num_train_epochs=self.config.num_train_epochs,
            weight_decay=self.config.weight_decay,
            save_strategy="epoch" if self.config.save_artifacts else "no",
            load_best_model_at_end=bool(self.config.save_artifacts),
            logging_steps=20,
            report_to="none",
            seed=self.config.seed,
        )
        if self.config.save_artifacts:
            args_kwargs["metric_for_best_model"] = "eval_loss"
            args_kwargs["greater_is_better"] = False
        args_kwargs[eval_key] = "epoch"
        args = TrainingArguments(**args_kwargs)

        trainer_params = inspect.signature(Trainer.__init__).parameters
        trainer_kwargs = dict(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
        )
        if "tokenizer" in trainer_params:
            trainer_kwargs["tokenizer"] = self.tokenizer
        elif "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = self.tokenizer
        trainer = Trainer(**trainer_kwargs)
        trainer.train()
        metrics = trainer.evaluate()
        if self.config.save_artifacts:
            trainer.save_model(self.config.output_dir)
            self.tokenizer.save_pretrained(self.config.output_dir)
        return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}

    def predict_mean_std(self, text: str, *, choices: Optional[Iterable[str]] = None) -> Tuple[float, float]:
        prepared = self._prep_text(text, choices=choices)
        inputs = self.tokenizer(
            prepared,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
            return_token_type_ids=False,
        )
        # XLM-R/RoBERTa do not require token_type_ids and this avoids MPS gather issues.
        inputs.pop("token_type_ids", None)
        self.model.eval()
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        try:
            with torch.no_grad():
                logits = self.model(**inputs).logits[0].detach().cpu().numpy()
        except RuntimeError as exc:
            msg = str(exc)
            if "Placeholder storage has not been allocated on MPS device" not in msg:
                raise
            # Robust fallback for Apple MPS runtime bug in some torch/transformers combos.
            self.model.to("cpu")
            cpu_inputs = {k: v.cpu() for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.model(**cpu_inputs).logits[0].detach().cpu().numpy()
        mean = float(np.clip(logits[0], 1e-4, 1.0 - 1e-4))
        std = float(np.clip(logits[1], 1e-4, 0.49))
        return mean, std

    def predict_distribution(self, text: str, *, choices: Optional[Iterable[str]] = None) -> Dict[str, float]:
        mean, std = self.predict_mean_std(text, choices=choices)
        alpha, beta = mean_std_to_alpha_beta(mean, std)
        return {"mean": mean, "std": std, "alpha": float(alpha), "beta": float(beta)}

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str) -> "EncoderMapper":
        obj = cls.__new__(cls)
        obj.config = EncoderMapperConfig(model_name=checkpoint_dir, output_dir=checkpoint_dir)
        obj.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        obj.model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
        return obj


def load_annotation_csv(csv_path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows
