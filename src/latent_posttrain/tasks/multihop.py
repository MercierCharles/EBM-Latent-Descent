from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class MultiHopExample:
    prompt: str
    cot: str
    answer: str
    difficulty: int
    # List of CoT prompt prefixes truncated after each "Step k" line.
    # cot_step_prompts[k-1] ends right after "Step k: ... = X" (before the newline).
    cot_step_lines: list[str]


def generate_multihop_dataset(
    num_samples: int,
    difficulty: int = 4,
    seed: int = 42,
    modulus: int = 10,
) -> list[MultiHopExample]:
    """Deterministic multi-hop variable-tracking & modular arithmetic benchmark.

    Difficulty D controls the exact number of sequential state updates the model must
    track in latent space before emitting the direct answer (no CoT), while `cot`
    provides the exact step-by-step trace for CoT -> Latent Flow distillation.
    """
    rng = random.Random(seed)
    var_names = ["a", "b", "c", "d", "e", "f"]
    examples: list[MultiHopExample] = []

    for _ in range(num_samples):
        n_vars = min(len(var_names), max(3, difficulty))
        names = var_names[:n_vars]
        state = {v: rng.randint(0, modulus - 1) for v in names}
        lines = [f"mod {modulus}; init " + ", ".join(f"{k}={state[k]}" for k in names)]
        cot_lines = ["Start: " + ", ".join(f"{k}={state[k]}" for k in names)]

        for step_idx in range(1, difficulty + 1):
            dst = rng.choice(names)
            src = rng.choice(names)
            op = rng.choice(["+", "-"])
            delta = rng.randint(1, modulus - 1)
            src_val = state[src]
            if op == "+":
                state[dst] = (src_val + delta) % modulus
            else:
                state[dst] = (src_val - delta) % modulus
            lines.append(f"{dst} = ({src} {op} {delta}) mod {modulus}")
            cot_lines.append(
                f"Step {step_idx}: {dst} = ({src_val} {op} {delta}) mod {modulus} = {state[dst]}"
            )

        target_var = rng.choice(names)
        lines.append(f"What is {target_var}? Answer:")
        cot_lines.append(f"Therefore {target_var} = {state[target_var]}.")
        examples.append(
            MultiHopExample(
                prompt="\n".join(lines),
                cot="\n".join(cot_lines),
                answer=str(state[target_var]),
                difficulty=difficulty,
                cot_step_lines=list(cot_lines),
            )
        )

    return examples


def verify_exact_int(prediction: str, gold: str) -> bool:
    tokens = [tok.strip(".,;:!?\n\t ") for tok in prediction.strip().split()]
    for tok in reversed(tokens):
        if tok.lstrip("-").isdigit():
            return tok == gold.strip()
    return False
