# Research Project Agent Guide

## Verification & Smoke-Test Gate (mandatory)

1. For reusable code (`src/`), run and report:
```sh
uv run ruff check . && uv run pytest
```
2. Before any long or GPU run, run a **fast smoke test** (1 batch / tiny subset / `--max-steps 2`) to verify shapes, finite loss (no NaNs), and output logging.

## Scientific Integrity & Reproducibility

- Log every experiment with: git commit (`git rev-parse --short HEAD`), seed, exact CLI/config, and raw metrics under `runs/<YYYYMMDD-HHMM>-<exp>/` (gitignored).
- Record every meaningful run and verdict (`keep`/`drop`) in `.memory/EXPERIMENTS.md`.
- **Never** modify evaluation scripts, validation/test splits, or metrics to inflate scores, and never report numbers you did not directly observe from command output.

## Repo Layout, Git & Compute

- Separate reusable code (`src/`, strict checks) from disposable experiments (`experiments/`, lightweight) and gitignored data/artifacts (`data/`, `runs/`, `checkpoints/`).
- Keep logic in `.py` modules, not notebooks; use notebooks only for exploration/plotting.
- **Branch naming**: `exp/<hypothesis>`, `data/<name>`, `analysis/<name>`, `infra/<name>`. Isolate parallel ablations in `--worktree new-child`.
- **Compute**: run quick edits/analysis locally; dispatch heavy training/sweeps to a configured remote GPU/HPC host.
- Never commit `.env*`, keys, datasets, or model weights.

## Stack Conventions (Python)

- Use `uv` for environments and dependencies (`uv run ...`, `uv add ...`); never install globally with `pip`.
- Format and lint with `ruff`; type-annotate public functions with modern syntax (`list[str]`, `X | None`).
- Use `pathlib.Path` over `os.path` string manipulation, and raise explicit exceptions instead of bare `except:`.
- Keep tests fast and deterministic with `pytest` (no hidden network calls).

## Durable Memory & Lab Notebook

Read `.memory/INDEX.md` and `.memory/EXPERIMENTS.md` at session start before proposing new experiments so we never repeat dead ends.
