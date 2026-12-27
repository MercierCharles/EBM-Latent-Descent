from __future__ import annotations

from pathlib import Path

from latent_posttrain.cli import eval_main, run_smoke, train_main
from latent_posttrain.config import load_config
from latent_posttrain.eval.metrics import compute_ece
from latent_posttrain.methods import METHOD_NAMES
from latent_posttrain.tasks.gsm8k import extract_gsm8k_gold, format_gsm8k_prompt, verify_gsm8k
from latent_posttrain.tasks.multihop import generate_multihop_dataset, verify_exact_int


def test_multihop_dataset_deterministic_and_verifiable() -> None:
    ds1 = generate_multihop_dataset(num_samples=8, difficulty=4, seed=123)
    ds2 = generate_multihop_dataset(num_samples=8, difficulty=4, seed=123)
    assert ds1 == ds2
    assert len(ds1) == 8
    for ex in ds1:
        assert verify_exact_int(f"The answer is {ex.answer}.", ex.answer)
        assert not verify_exact_int("999999", ex.answer)


def test_gsm8k_parsing_and_verification() -> None:
    gold = extract_gsm8k_gold("3 + 4 = 7\n#### 1,234")
    assert gold == "1234"
    assert verify_gsm8k("Step 1...\n#### 1,234", gold)
    assert verify_gsm8k("Final answer is 1234.0", gold)
    assert not verify_gsm8k("Final answer is 1235", gold)
    assert "final numeric" in format_gsm8k_prompt("2+2?", mode="direct").lower()
    assert "####" in format_gsm8k_prompt("2+2?", mode="short_cot")


def test_ece_metric_bounds() -> None:
    assert compute_ece([1.0, 1.0], [1, 1]) == 0.0
    assert abs(compute_ece([1.0, 1.0], [0, 0]) - 1.0) < 1e-6


def test_configs_load_and_cli_smoke_runs(tmp_path: Path) -> None:
    cfg_dir = Path(__file__).resolve().parent.parent / "configs"
    for name in METHOD_NAMES:
        cfg = load_config(cfg_dir / f"{name}.yaml")
        assert cfg.method.name == name

    run_smoke(list(METHOD_NAMES))

    # End-to-end tiny train + eval sweep writing into tmp_path via config copy.
    cfg_text = (cfg_dir / "loop.yaml").read_text(encoding="utf-8")
    tmp_cfg = tmp_path / "loop.yaml"
    tmp_cfg.write_text(cfg_text + f"\n  output_dir: {tmp_path / 'runs'}\n", encoding="utf-8")
    train_main(["--config", str(tmp_cfg), "--backbone", "tiny", "--max-steps", "2"])
    eval_main(
        ["--config", str(tmp_cfg), "--backbone", "tiny", "--steps", "1,2", "--num-samples", "4"]
    )
    saved = list((tmp_path / "runs").glob("*/metrics.json"))
    assert len(saved) >= 2
