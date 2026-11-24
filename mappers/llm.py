"""
mappers/llm.py

Small-LLM finetuning starter for uncertainty mapping.
This module prepares instruction-style data and provides optional LoRA SFT.
"""

from __future__ import annotations

import csv
import inspect
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mappers.mask_answer import mask_expression, row_choices
from mappers.similarity import mean_std_to_alpha_beta, row_to_targets


SYSTEM_PROMPT = (
    "You map uncertainty expressions to a Beta distribution over correctness probability. "
    "Return strict JSON with keys: mean, std."
)


@dataclass
class LLMMapperConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_length: int = 256
    max_new_tokens: int = 48
    temperature: float = 0.0
    mask_letters: bool = True
    mask_choices: bool = False


class LLMMapper:
    def __init__(self, config: Optional[LLMMapperConfig] = None):
        self.config = config or LLMMapperConfig()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            padding_side="left",
        )
        self.model = AutoModelForCausalLM.from_pretrained(self.config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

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

    def _build_inference_prompt(self, text: str) -> str:
        return (
            f"{SYSTEM_PROMPT}\n"
            "Expression:\n"
            f"{text}\n\n"
            'Output JSON only, for example: {"mean": 0.72, "std": 0.11}'
        )

    def predict_mean_std(self, text: str, *, choices: Optional[Iterable[str]] = None) -> Tuple[float, float]:
        prepared = self._prep_text(text, choices=choices)
        prompt = self._build_inference_prompt(prepared)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.config.max_length)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.temperature > 0,
                temperature=max(self.config.temperature, 1e-5),
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen = self.tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        mean, std = self._parse_mean_std(gen)
        return mean, std

    def predict_distribution(self, text: str, *, choices: Optional[Iterable[str]] = None) -> Dict[str, float]:
        mean, std = self.predict_mean_std(text, choices=choices)
        alpha, beta = mean_std_to_alpha_beta(mean, std)
        return {"mean": mean, "std": std, "alpha": float(alpha), "beta": float(beta)}

    @staticmethod
    def _parse_mean_std(raw_text: str) -> Tuple[float, float]:
        try:
            maybe_json = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
            blob = maybe_json.group(0) if maybe_json else raw_text
            data = json.loads(blob)
            mean = float(np.clip(float(data["mean"]), 1e-4, 1.0 - 1e-4))
            std = float(np.clip(float(data["std"]), 1e-4, 0.49))
            return mean, std
        except Exception:
            return 0.5, 0.15


def build_sft_samples(rows: Sequence[Dict[str, str]], *, mask_letters: bool = True, mask_choices: bool = False) -> List[Dict[str, str]]:
    """
    Convert annotation rows into instruction SFT records.
    """
    samples: List[Dict[str, str]] = []
    for row in rows:
        text = mask_expression(
            str(row.get("LLM_Answer", "")),
            mask_letters=mask_letters,
            mask_choices=mask_choices,
            choices=row_choices(row),
        )
        mean, std = row_to_targets(row)
        prompt = (
            f"{SYSTEM_PROMPT}\n"
            f"Expression:\n{text}\n\n"
            "Output JSON only."
        )
        completion = json.dumps({"mean": mean, "std": std}, ensure_ascii=False)
        samples.append({"prompt": prompt, "completion": completion})
    return samples


def save_sft_jsonl(samples: Sequence[Dict[str, str]], out_path: str) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def load_annotation_csv(csv_path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def train_lora_sft(
    train_jsonl: str,
    output_dir: str = "mappers/checkpoints/llm_mapper_lora",
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    num_train_epochs: int = 3,
):
    """
    Optional: LoRA SFT training entrypoint.
    Requires: trl + peft + datasets.
    """
    try:
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import Trainer, TrainingArguments
    except ImportError as exc:
        raise ImportError(
            "train_lora_sft requires `datasets`, `peft`, and `trl/transformers` stack."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_name)
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_config)

    ds = load_dataset("json", data_files={"train": train_jsonl})["train"]

    def _format_and_tokenize(batch):
        text = [p + "\n" + c for p, c in zip(batch["prompt"], batch["completion"])]
        out = tokenizer(text, truncation=True, padding="max_length", max_length=256)
        out["labels"] = out["input_ids"].copy()
        return out

    tokenized = ds.map(_format_and_tokenize, batched=True, remove_columns=ds.column_names)

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        logging_steps=20,
        save_strategy="epoch",
        report_to="none",
    )
    trainer_params = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs = dict(model=model, args=args, train_dataset=tokenized)
    if "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    trainer = Trainer(**trainer_kwargs)
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir
