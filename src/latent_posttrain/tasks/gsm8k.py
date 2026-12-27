from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GSM8KExample:
    question: str
    answer: str
    full_solution: str


_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def extract_gsm8k_gold(answer_field: str) -> str:
    if "####" in answer_field:
        answer_field = answer_field.split("####")[-1]
    match = _NUMBER_RE.findall(answer_field)
    if not match:
        raise ValueError(f"Could not extract numeric answer from: {answer_field!r}")
    return match[-1].replace(",", "")


def extract_predicted_number(text: str) -> str | None:
    if "####" in text:
        text = text.split("####")[-1]
    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def verify_gsm8k(prediction: str, gold: str) -> bool:
    pred = extract_predicted_number(prediction)
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold.replace(",", ""))) < 1e-6
    except ValueError:
        return pred == gold


def format_gsm8k_prompt(question: str, *, mode: str = "direct") -> str:
    if mode == "direct":
        return f"Question: {question}\nGive only the final numeric answer.\nAnswer:"
    if mode == "short_cot":
        return (
            f"Question: {question}\n"
            "Solve concisely in at most 3 short lines, ending with #### <number>.\nSolution:"
        )
    raise ValueError(f"Unknown GSM8K prompt mode: {mode}")


def load_gsm8k_split(split: str = "test", limit: int | None = None) -> list[GSM8KExample]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return [
        GSM8KExample(
            question=row["question"],
            answer=extract_gsm8k_gold(row["answer"]),
            full_solution=row["answer"],
        )
        for row in ds
    ]
