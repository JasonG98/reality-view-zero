"""CLI 参数解析、中文帮助排版、延迟导入与子命令调度的契约测试。"""

import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from unittest.mock import Mock

import pytest

from rvz import cli
from rvz.config import Config
from rvz.evaluate.bench import BenchReport, LatencyStats
from rvz.evaluate.buckets import MetricSummary
from rvz.evaluate.metrics import EvalReport
from rvz.evaluate.rollout import RolloutReport, RolloutStepMetrics

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _cell_width(text: str) -> int:
    return sum(
        0 if unicodedata.combining(char) else 2 if unicodedata.east_asian_width(char) in "WF" else 1
        for char in _ANSI_RE.sub("", text)
    )


def test_cli_import_and_help_do_not_load_heavy_deps() -> None:
    """导入 rvz.cli 与渲染帮助页不得提前引入 torch 或 mujoco。"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, rvz.cli\n"
                "try:\n"
                "    rvz.cli.parse_command(['--help'])\n"
                "except SystemExit as exc:\n"
                "    assert exc.code == 0\n"
                "assert 'torch' not in sys.modules and 'mujoco' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"rvz.cli --help 引入了重型依赖或执行失败：{proc.stderr}"


@pytest.mark.parametrize("argv", [["--help"], ["eval", "--help"], ["viewer", "--help"]])
def test_cli_unicode_help_box_alignment(capsys: pytest.CaptureFixture[str], argv: list[str]) -> None:
    """中文帮助页面板各行按终端显示列宽严格对齐，无宽字符越界。"""
    with pytest.raises(SystemExit) as exc_info:
        cli.parse_command(argv)
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    plain_lines = [_ANSI_RE.sub("", line) for line in output.splitlines()]
    panel_lines = [line for line in plain_lines if line.startswith(("╭", "│", "╰", " "))]
    assert panel_lines
    widths = {_cell_width(line) for line in panel_lines}
    assert len(widths) == 1, f"帮助页面板列宽不一致：{widths}\n{output}"


@pytest.mark.parametrize(("passed", "expected_exit_code"), [(True, 0), (False, 1)])
def test_doctor_arguments_and_exit_code(monkeypatch: pytest.MonkeyPatch, passed: bool, expected_exit_code: int) -> None:
    config = Config()
    load_config = Mock(return_value=config)
    run_doctor = Mock(return_value={"checks": [], "passed": passed, "platform": "test"})
    monkeypatch.setattr(cli, "load_config", load_config)
    monkeypatch.setattr("rvz.doctor.run_doctor", run_doctor)

    exit_code = cli.main(
        [
            "doctor",
            "--config",
            "configs/mac_debug.yaml",
            "--set",
            "sim.drone_res=64",
            "--set",
            "train.batch=8",
            "--download",
        ]
    )

    assert exit_code == expected_exit_code
    load_config.assert_called_once_with("configs/mac_debug.yaml", ["sim.drone_res=64", "train.batch=8"])
    run_doctor.assert_called_once_with(config, download=True)


def test_gen_data_arguments_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    load_config = Mock(return_value=config)
    generate_many = Mock()
    monkeypatch.setattr(cli, "load_config", load_config)
    monkeypatch.setattr("rvz.sim.record.generate_many", generate_many)

    exit_code = cli.main(
        [
            "gen-data",
            "--seeds",
            "2:5",
            "--workers",
            "2",
            "--out",
            "data/test",
            "--set",
            "sim.steps=2",
        ]
    )

    assert exit_code == 0
    load_config.assert_called_once_with(None, ["sim.steps=2"])
    generate_many.assert_called_once_with([2, 3, 4], config.sim, "data/test", 2)


@pytest.mark.parametrize("seeds", ["2", "2:", "3:3", "-1:2", "a:b"])
def test_gen_data_rejects_invalid_seed_range(monkeypatch: pytest.MonkeyPatch, seeds: str) -> None:
    monkeypatch.setattr(cli, "load_config", Mock(return_value=Config()))
    generate_many = Mock()
    monkeypatch.setattr("rvz.sim.record.generate_many", generate_many)
    with pytest.raises(ValueError, match="seeds"):
        cli.main(["gen-data", "--seeds", seeds])
    generate_many.assert_not_called()


def test_viz_episode_arguments_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    load_config = Mock(return_value=config)
    viz_episode = Mock(return_value={"overview": "runs/viz/overview.png"})
    monkeypatch.setattr(cli, "load_config", load_config)
    monkeypatch.setattr("rvz.data.viz.viz_episode", viz_episode)

    exit_code = cli.main(
        [
            "viz-episode",
            "--episode",
            "data/raw/ep_000002.npz",
            "--out",
            "runs/viz/test",
            "--step",
            "2",
            "--drone-index",
            "1",
        ]
    )

    assert exit_code == 0
    load_config.assert_called_once_with(None, [])
    viz_episode.assert_called_once_with("data/raw/ep_000002.npz", "runs/viz/test", step=2, drone_index=1)


def test_viewer_arguments_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    load_config = Mock(return_value=config)
    run_viewer = Mock()
    monkeypatch.setattr(cli, "load_config", load_config)
    monkeypatch.setattr("rvz.viewer.tk.run_viewer", run_viewer)

    exit_code = cli.main(
        ["viewer", "--config", "configs/mac_debug.yaml", "--seed", "6", "--drone-index", "1", "--set", "sim.dt=0.05"]
    )

    assert exit_code == 0
    load_config.assert_called_once_with("configs/mac_debug.yaml", ["sim.dt=0.05"])
    run_viewer.assert_called_once_with(6, config, drone_index=1)


@pytest.mark.parametrize(("overrides", "drone_res"), [([], 768), (["--set", "sim.drone_res=640"], 640)])
def test_viewer_uses_high_resolution_warehouse_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, overrides: list[str], drone_res: int
) -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "viewer.yaml"
    load_config = Mock(wraps=cli.load_config)
    run_viewer = Mock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_config", load_config)
    monkeypatch.setattr("rvz.viewer.tk.run_viewer", run_viewer)

    assert cli.main(["viewer", *overrides]) == 0

    load_config.assert_called_once_with(str(config_path), overrides[1:])
    config = run_viewer.call_args.args[1]
    assert config.sim.scene == "small_warehouse"
    assert (config.sim.robot_res, config.sim.drone_res) == (512, drone_res)


def test_cache_feats_arguments_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    encoder = Mock()
    monkeypatch.setattr(cli, "load_config", Mock(return_value=config))
    from_config = Mock(return_value=encoder)
    monkeypatch.setattr("rvz.models.encoder.FrozenEncoder.from_config", from_config)
    cache_mock = Mock(return_value={"total": 2, "cached": 2, "skipped": 0})
    monkeypatch.setattr("rvz.data.features.cache_features", cache_mock)

    exit_code = cli.main(["cache-feats", "--seeds", "0:2", "--batch-size", "8", "--out", "data/feats/custom"])

    assert exit_code == 0
    from_config.assert_called_once_with(config.encoder)
    cache_mock.assert_called_once_with(
        config.data.raw_dir,
        Path("data/feats/custom"),
        encoder,
        config.encoder,
        seeds=[0, 1],
        batch_size=8,
    )


def test_train_arguments_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    monkeypatch.setattr(cli, "load_config", Mock(return_value=config))
    run_train_mock = Mock(return_value=Path("runs/reg_d0/ckpt/latest.pt"))
    monkeypatch.setattr("rvz.train.loop.run", run_train_mock)

    exit_code = cli.main(["train", "--stage", "regress", "--run", "reg_d0", "--resume", "--overfit-episode", "7"])

    assert exit_code == 0
    run_train_mock.assert_called_once_with(
        config,
        "regress",
        Path("runs/reg_d0"),
        resume=True,
        init_from=None,
        overfit_seed=7,
    )

    run_train_mock.reset_mock()
    exit_code = cli.main(["train", "--stage", "fm_rec", "--run", "rec_d1", "--init-from", "runs/fm/ckpt/latest.pt"])
    assert exit_code == 0
    run_train_mock.assert_called_once_with(
        config,
        "fm_rec",
        Path("runs/rec_d1"),
        resume=False,
        init_from="runs/fm/ckpt/latest.pt",
        overfit_seed=None,
    )


def test_eval_arguments_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    monkeypatch.setattr(cli, "load_config", Mock(return_value=config))
    dummy = EvalReport(
        name="copy_nearest_cam",
        split="val",
        num_samples=2,
        lpips=MetricSummary(0.2, 0.01),
        psnr=MetricSummary(18.0, 0.5),
        ssim=MetricSummary(0.6, 0.02),
        platform="test",
        git_hash=None,
        timestamp="now",
    )
    eval_nearest = Mock(return_value=dummy)
    eval_ckpt = Mock(return_value=dummy)
    monkeypatch.setattr("rvz.evaluate.metrics.evaluate_copy_nearest_cam", eval_nearest)
    monkeypatch.setattr("rvz.evaluate.metrics.evaluate_checkpoint", eval_ckpt)

    assert cli.main(["eval", "--baseline", "copy_nearest_cam", "--out", "runs/out_n"]) == 0
    eval_nearest.assert_called_once_with(
        config,
        split="val",
        seeds=None,
        out_dir=Path("runs/out_n"),
        compute_buckets=False,
        max_samples=None,
    )

    assert (
        cli.main(
            [
                "eval",
                "--checkpoint",
                "runs/r/ckpt/latest.pt",
                "--no-use-ema",
                "--steps",
                "4",
                "--buckets",
                "--ablation",
                "no_pose",
                "--max-samples",
                "10",
            ]
        )
        == 0
    )
    eval_ckpt.assert_called_once_with(
        "runs/r/ckpt/latest.pt",
        config,
        split="val",
        seeds=None,
        out_dir=Path("runs/eval_latest"),
        use_ema=False,
        steps=4,
        ablation="no_pose",
        compute_buckets=True,
        max_samples=10,
    )

    eval_multi = Mock(return_value=[dummy, dummy])
    monkeypatch.setattr("rvz.evaluate.metrics.evaluate_checkpoint_multi_steps", eval_multi)
    assert cli.main(["eval", "--checkpoint", "runs/r/ckpt/latest.pt", "--steps", "1,2,4,50", "--out", "runs/m"]) == 0
    eval_multi.assert_called_once_with(
        "runs/r/ckpt/latest.pt",
        config,
        steps_list=[1, 2, 4, 50],
        split="val",
        seeds=None,
        out_dir=Path("runs/m"),
        use_ema=True,
        ablation="none",
        compute_buckets=False,
        max_samples=None,
    )

    with pytest.raises(ValueError, match="rollout"):
        cli.main(["eval", "--checkpoint", "runs/r/ckpt/latest.pt", "--rollout", "10", "--steps", "1,4"])

    with pytest.raises(ValueError, match=r"只能指定"):
        cli.main(["eval"])

    rollout_dummy = RolloutReport(
        name="fm_rec",
        split="val",
        num_trajectories=2,
        rollout_steps=10,
        start_step=1,
        sample_steps=50,
        prev_noise_infer=0.15,
        per_step=[RolloutStepMetrics(1, MetricSummary(0.2, 0.01), MetricSummary(21.0, 0.5), MetricSummary(0.7, 0.02))],
        overall_lpips=MetricSummary(0.2, 0.01),
        overall_psnr=MetricSummary(21.0, 0.5),
        overall_ssim=MetricSummary(0.7, 0.02),
        step1_lpips=0.2,
        stepK_lpips=0.21,
        drift_ratio=1.05,
        drift_threshold=1.3,
        drift_passed=True,
        platform="test",
        git_hash=None,
        timestamp="now",
        checkpoint="runs/r/ckpt/latest.pt",
        use_ema=True,
    )
    eval_rollout_mock = Mock(return_value=rollout_dummy)
    monkeypatch.setattr("rvz.evaluate.rollout.evaluate_rollout", eval_rollout_mock)
    assert (
        cli.main(
            [
                "eval",
                "--checkpoint",
                "runs/r/ckpt/latest.pt",
                "--rollout",
                "10",
                "--rollout-start",
                "5",
                "--prev-noise",
                "0.2",
                "--steps",
                "50",
            ]
        )
        == 0
    )
    eval_rollout_mock.assert_called_once_with(
        "runs/r/ckpt/latest.pt",
        config,
        split="val",
        seeds=None,
        out_dir=Path("runs/rollout_latest"),
        use_ema=True,
        steps=50,
        rollout_steps=10,
        start_step=5,
        prev_noise_infer=0.2,
        drop_cams=0,
        max_trajectories=None,
    )


def test_sample_arguments_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    monkeypatch.setattr(cli, "load_config", Mock(return_value=config))
    sample_mock = Mock(return_value={"comparison": Path("runs/samples/out/comparison.png")})
    monkeypatch.setattr("rvz.evaluate.report.sample_checkpoint", sample_mock)

    exit_code = cli.main(
        [
            "sample",
            "--checkpoint",
            "runs/fm/ckpt/latest.pt",
            "--seed",
            "10000",
            "--step",
            "12",
            "--drone-index",
            "1",
            "--steps",
            "50",
            "--out",
            "runs/samples/out",
            "--no-use-ema",
            "--sample-seed",
            "7",
        ]
    )

    assert exit_code == 0
    sample_mock.assert_called_once_with(
        "runs/fm/ckpt/latest.pt",
        config,
        seed=10000,
        step=12,
        drone_index=1,
        steps=50,
        out_dir="runs/samples/out",
        use_ema=False,
        sample_seed=7,
    )

    rollout_sample_mock = Mock(return_value={"strip": Path("runs/samples/r/rollout_strip.png")})
    monkeypatch.setattr("rvz.evaluate.report.sample_rollout_checkpoint", rollout_sample_mock)
    assert (
        cli.main(
            [
                "sample",
                "--checkpoint",
                "runs/rec/ckpt/latest.pt",
                "--seed",
                "10000",
                "--step",
                "1",
                "--rollout-steps",
                "10",
                "--prev-noise",
                "0.15",
                "--out",
                "runs/samples/r",
            ]
        )
        == 0
    )
    rollout_sample_mock.assert_called_once_with(
        "runs/rec/ckpt/latest.pt",
        config,
        seed=10000,
        start_step=1,
        drone_index=0,
        rollout_steps=10,
        steps=50,
        prev_noise_infer=0.15,
        out_dir="runs/samples/r",
        use_ema=True,
        sample_seed=0,
    )


def test_bench_arguments_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    monkeypatch.setattr(cli, "load_config", Mock(return_value=config))
    bench_dummy = BenchReport(
        platform="linux-x86_64",
        device="cpu",
        device_name="cpu",
        torch_version="2.0",
        rvz_version="0.1.0",
        git_hash=None,
        timestamp="now",
        checkpoint="runs/mf/ckpt/latest.pt",
        stage="meanflow",
        use_ema=True,
        model_meta={"dim": 16},
        params=1000,
        batch_size=1,
        warmup=2,
        iters=5,
        results=[LatencyStats(1, "meanflow", 1, 2, 5, 1.0, 0.1, 1.0, 1.1, 1000.0, None)],
    )
    bench_mock = Mock(return_value=bench_dummy)
    monkeypatch.setattr("rvz.evaluate.bench.benchmark_latency", bench_mock)

    exit_code = cli.main(
        [
            "bench",
            "--checkpoint",
            "runs/mf/ckpt/latest.pt",
            "--steps",
            "1,2,4,50",
            "--kind",
            "meanflow",
            "--warmup",
            "2",
            "--iters",
            "5",
            "--include-encoder",
            "--out",
            "runs/bench_test",
        ]
    )
    assert exit_code == 0
    bench_mock.assert_called_once_with(
        config,
        checkpoint_path="runs/mf/ckpt/latest.pt",
        steps_list=[1, 2, 4, 50],
        kind="meanflow",
        use_prev=None,
        warmup=2,
        iters=5,
        use_ema=True,
        include_encoder=True,
        out_dir=Path("runs/bench_test"),
    )

    with pytest.raises(ValueError, match="steps"):
        cli.main(["bench", "--steps", "0,4"])
