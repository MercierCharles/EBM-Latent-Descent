from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.tasks.gsm8k import format_gsm8k_prompt, load_gsm8k_split
from latent_posttrain.tasks.multihop import generate_multihop_dataset


@dataclass(frozen=True)
class TaskSample:
    """Unified sample with direct (no-CoT), correct CoT, and corrupted CoT prompts."""

    direct_prompt: str
    cot_prompt: str
    wrong_cot_prompt: str
    answer: str
    # Prompt prefixes truncated after each CoT reasoning step (for process supervision).
    # cot_step_prompts[k] ends right after the k-th reasoning step's result.
    cot_step_prompts: list[str] = field(default_factory=list)


_INT_RE = re.compile(r"\b\d+\b")


def _corrupt_cot_numbers(cot: str, rng: random.Random) -> str:
    """Create a realistic hard-negative reasoning trace by perturbing intermediate numbers."""

    def _bump(match: re.Match[str]) -> str:
        val = int(match.group(0))
        return str(val + rng.choice([1, 2, 3]))

    corrupted = _INT_RE.sub(_bump, cot, count=3)
    return corrupted if corrupted != cot else f"{cot}\nNote: wait, maybe off by 1."


def _corrupt_multihop_cot(cot: str, gold_answer: str, rng: random.Random, modulus: int = 10) -> str:
    """Perturb intermediate steps AND the final conclusion so wrong CoT predicts a wrong answer."""
    lines = cot.splitlines()
    if not lines:
        wrong_ans = str((int(gold_answer) + rng.randint(1, modulus - 1)) % modulus)
        return f"Therefore answer = {wrong_ans}."

    # Perturb intermediate step results (keeping initial state plausible).
    corrupted_lines: list[str] = []
    for idx, line in enumerate(lines[:-1]):
        if idx > 0 and "=" in line:
            head, tail = line.rsplit("=", 1)
            m = _INT_RE.search(tail)
            if m:
                val = int(m.group(0))
                new_val = (val + rng.randint(1, modulus - 1)) % modulus
                line = f"{head}= {new_val}"
        corrupted_lines.append(line)

    # Guarantee final line concludes a wrong answer != gold_answer.
    gold_int = int(gold_answer.strip())
    wrong_ans = str((gold_int + rng.randint(1, modulus - 1)) % modulus)
    last_line = lines[-1]
    if "=" in last_line:
        prefix = last_line.rsplit("=", 1)[0]
        corrupted_lines.append(f"{prefix}= {wrong_ans}.")
    else:
        corrupted_lines.append(f"Therefore result = {wrong_ans}.")
    return "\n".join(corrupted_lines)


def _corrupt_gsm8k_cot(sol_body: str, gold_answer: str, rng: random.Random) -> str:
    """Perturb GSM8K reasoning AND ensure the final stated numeric conclusion is wrong."""
    gold_clean = gold_answer.strip().replace(",", "")
    try:
        gold_num = int(float(gold_clean))
        delta = rng.choice([-7, -5, -3, -2, -1, 1, 2, 3, 5, 7])
        wrong_num = max(0, gold_num + delta)
        if wrong_num == gold_num:
            wrong_num = gold_num + 1
        wrong_str = str(wrong_num)
    except ValueError:
        wrong_str = "0"

    corrupted = _corrupt_cot_numbers(sol_body, rng)
    # Replace trailing occurrences of the gold answer so Coda won't just copy it.
    if gold_clean and gold_clean in corrupted:
        corrupted = re.sub(rf"\b{re.escape(gold_clean)}\b", wrong_str, corrupted)
    corrupted = f"{corrupted}\nTherefore the final answer is {wrong_str}."
    return corrupted


def build_task_samples(
    task: str,
    num_samples: int,
    *,
    difficulty: int = 4,
    seed: int = 42,
    split: str = "train",
) -> list[TaskSample]:
    rng = random.Random(seed)
    if task == "multihop":
        exs = generate_multihop_dataset(num_samples=num_samples, difficulty=difficulty, seed=seed)
        samples: list[TaskSample] = []
        for ex in exs:
            body = ex.prompt.rsplit("Answer:", 1)[0].rstrip()
            cot_prompt = f"{body}\nReasoning:\n{ex.cot}\nAnswer:"
            wrong_cot = _corrupt_multihop_cot(ex.cot, ex.answer, rng)
            wrong_prompt = f"{body}\nReasoning:\n{wrong_cot}\nAnswer:"
            # Build step-wise prefixes: after "Start", after "Step 1", ..., after "Step D".
            # Each prefix ends right after a step's result, before the next "\n".
            cot_step_prompts: list[str] = []
            lines = ex.cot_step_lines  # ["Start: ...", "Step 1: ...", ..., "Therefore ..."]
            for k in range(len(lines)):
                if lines[k].startswith("Therefore"):
                    break
                prefix_lines = lines[: k + 1]
                prefix_cot = "\n".join(prefix_lines)
                cot_step_prompts.append(f"{body}\nReasoning:\n{prefix_cot}")
            samples.append(
                TaskSample(
                    direct_prompt=ex.prompt,
                    cot_prompt=cot_prompt,
                    wrong_cot_prompt=wrong_prompt,
                    answer=ex.answer,
                    cot_step_prompts=cot_step_prompts,
                )
            )
        return samples

    if task == "gsm8k":
        exs = load_gsm8k_split(split=split, limit=num_samples)
        samples = []
        for ex in exs:
            direct = format_gsm8k_prompt(ex.question, mode="direct")
            sol_body = ex.full_solution.split("####")[0].strip()
            cot_prompt = (
                f"Question: {ex.question}\n"
                f"Reasoning:\n{sol_body}\n"
                "Give only the final numeric answer.\nAnswer:"
            )
            wrong_body = _corrupt_gsm8k_cot(sol_body, ex.answer, rng)
            wrong_prompt = (
                f"Question: {ex.question}\n"
                f"Reasoning:\n{wrong_body}\n"
                "Give only the final numeric answer.\nAnswer:"
            )
            samples.append(
                TaskSample(
                    direct_prompt=direct,
                    cot_prompt=cot_prompt,
                    wrong_cot_prompt=wrong_prompt,
                    answer=ex.answer,
                )
            )
        return samples

    raise ValueError(f"Unsupported task: {task!r} (expected 'multihop' or 'gsm8k')")


def encode_prompt_and_target_token(
    prompt: str,
    answer: str,
    *,
    backbone: SplitBackbone,
    tokenizer: Any | None,
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Encode prompt -> (1, seq_len) ids and first non-whitespace token id of the gold answer.

    Appends a single space to `prompt` (e.g. `Answer: `) when it ends with `:` so BPE
    tokenizers like Qwen3 do not emit a standalone space token as the prediction target.
    """
    clean_prompt = f"{prompt} " if prompt.endswith(":") else prompt
    clean_answer = answer.strip()
    if backbone.is_tiny or tokenizer is None:
        p_ids = [b % backbone.vocab_size for b in clean_prompt.encode()][-max_len:]
        a_ids = [b % backbone.vocab_size for b in clean_answer.encode()]
        target_id = a_ids[0] if a_ids else 0
    else:
        p_ids = tokenizer.encode(clean_prompt, add_special_tokens=True)[-max_len:]
        a_ids = tokenizer.encode(clean_answer, add_special_tokens=False)
        if not a_ids:
            raise ValueError(f"Empty tokenization for answer: {clean_answer!r}")
        target_id = int(a_ids[0])
    return torch.tensor([p_ids], dtype=torch.long, device=device), target_id


def encode_prompts_left_padded(
    prompts: list[str],
    answers: list[str],
    *,
    backbone: SplitBackbone,
    tokenizer: Any | None,
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad a batch of prompts so the decision bottleneck is always at index -1.

    Returns (input_ids, attention_mask, target_ids) with shapes (B, S), (B, S), (B,).
    """
    seqs: list[list[int]] = []
    tgts: list[int] = []
    pad_id = 0
    if tokenizer is not None:
        if getattr(tokenizer, "pad_token_id", None) is not None:
            pad_id = int(tokenizer.pad_token_id)
        elif getattr(tokenizer, "eos_token_id", None) is not None:
            pad_id = int(tokenizer.eos_token_id)

    for prompt, answer in zip(prompts, answers, strict=True):
        ids_1, tgt = encode_prompt_and_target_token(
            prompt,
            answer,
            backbone=backbone,
            tokenizer=tokenizer,
            max_len=max_len,
            device=torch.device("cpu"),
        )
        seqs.append(ids_1[0].tolist())
        tgts.append(tgt)

    max_s = max(len(s) for s in seqs)
    padded_ids = torch.full((len(seqs), max_s), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(seqs), max_s), dtype=torch.long)
    for i, s in enumerate(seqs):
        start = max_s - len(s)
        padded_ids[i, start:] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, start:] = 1
    return (
        padded_ids.to(device),
        attn_mask.to(device),
        torch.tensor(tgts, dtype=torch.long, device=device),
    )


@torch.no_grad()
def extract_bottleneck(
    backbone: SplitBackbone, prompt_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (prelude_last, core_last) each of shape (1, hidden_size) at the final token."""
    p_seq = backbone.run_prelude(prompt_ids)
    h_seq = backbone.run_core(p_seq)
    return p_seq[:, -1, :].detach(), h_seq[:, -1, :].detach()


def decode_from_core_seq(
    backbone: SplitBackbone,
    h_seq: torch.Tensor,
    refined_last: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Replace only the final post-core token in precomputed `h_seq` and decode via Coda.

    `h_seq`: (B, S, D), `refined_last`: (B, D) -> returns next-token logits (B, vocab_size).
    """
    h_mod = torch.cat(
        [h_seq[:, :-1, :], refined_last.unsqueeze(1).to(h_seq.dtype)],
        dim=1,
    )
    logits = backbone.run_coda(h_mod, attention_mask=attention_mask, last_token_only=True)
    return logits[:, -1, :]


def decode_bottleneck_logits(
    backbone: SplitBackbone,
    prompt_ids: torch.Tensor,
    refined_last: torch.Tensor,
) -> torch.Tensor:
    """Replace only the final post-core token with `refined_last` and decode via frozen Coda.

    Keeps the entire prompt prefix strictly untouched and on-manifold.
    `refined_last`: (1, hidden_size) -> returns next-token logits of shape (1, vocab_size).
    """
    with torch.no_grad():
        p_seq = backbone.run_prelude(prompt_ids)
        h_seq = backbone.run_core(p_seq)
    return decode_from_core_seq(backbone, h_seq, refined_last)
