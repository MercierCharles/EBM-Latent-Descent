from __future__ import annotations

from pathlib import Path

from latent_posttrain.pipelines.ebm_descent import main as ebm_main
from latent_posttrain.pipelines.flow_distill import main as flow_main


def test_flow_distill_pipeline_end_to_end(tmp_path: Path) -> None:
    cache = tmp_path / "flow_cache.pt"
    out_dir = tmp_path / "runs"
    flow_main(
        [
            "--backbone",
            "tiny",
            "--task",
            "multihop",
            "--difficulty",
            "3",
            "--train-samples",
            "8",
            "--eval-samples",
            "4",
            "--stage-a-steps",
            "10",
            "--stage-b-steps",
            "4",
            "--steps",
            "0,1,2,4",
            "--cache-path",
            str(cache),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert cache.exists()
    assert len(list(out_dir.glob("*/metrics.json"))) == 1


def test_ebm_descent_pipeline_end_to_end(tmp_path: Path) -> None:
    cache = tmp_path / "ebm_cache.pt"
    out_dir = tmp_path / "runs"
    ebm_main(
        [
            "--backbone",
            "tiny",
            "--task",
            "multihop",
            "--difficulty",
            "3",
            "--train-samples",
            "8",
            "--eval-samples",
            "4",
            "--train-steps",
            "12",
            "--k-grid",
            "0,5",
            "--eps-grid",
            "0.5,1.0",
            "--rerank-n",
            "4",
            "--cache-path",
            str(cache),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert cache.exists()
    assert len(list(out_dir.glob("*/metrics.json"))) == 1
