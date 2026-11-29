"""M8 单元测试：LoRA merge_and_unload、梯度累积与 p_drop 退火、交互仿真与实时三栏推理压测（离线 CPU）。"""

import json
import math
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest
import torch
from PIL import Image
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from fakes import DeterministicFakeEncoder, write_synthetic_episode
from rvz import cli
from rvz.config import Config, DataConfig, EncoderConfig, EvalConfig, ModelConfig, SimConfig, TrainConfig, load_config
from rvz.data.features import cache_features, feature_cache_dir
from rvz.evaluate.bench import benchmark_latency
from rvz.evaluate.metrics import load_checkpoint_bundle
from rvz.models.encoder import FrozenEncoder
from rvz.sim.record import DronePoseOffset, InteractiveSimLoop
from rvz.train.loop import p_drop_at_step
from rvz.train.loop import run as run_train
from rvz.viewer import LiveInferenceSession, run_viewer_headless


def _mock_lpips(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean(dim=(1, 2, 3))


def _make_tiny_encoder() -> FrozenEncoder:
    cfg = DINOv3ViTConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=32,
        patch_size=16,
        num_register_tokens=2,
    )
    return FrozenEncoder(
        DINOv3ViTModel(cfg),
        encoder_id="test/tiny-dinov3",
        revision="unit-rev-1",
        input_res=32,
        patch_size=16,
        num_register_tokens=2,
        embed_dim=32,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )


def test_merge_lora_matches_unmerged_output_and_bench_flag(tmp_path: Path) -> None:
    """merge_lora() 合并后的冻结主干与合并前 PeftModel 输出精确一致，且 bench --merge-lora 生效。"""
    encoder = _make_tiny_encoder()
    encoder.enable_lora(r=4, alpha=8)
    with torch.no_grad():
        for param in encoder.lora_parameters():
            param.normal_(std=0.05)

    rgb = torch.rand(2, 3, 32, 32)
    unmerged = encoder.encode(rgb)
    encoder.merge_lora()
    assert encoder.lora_merged is True and encoder.lora_enabled is False
    assert all(not p.requires_grad for p in encoder.parameters())
    merged = encoder.encode(rgb)
    torch.testing.assert_close(merged, unmerged, rtol=0.0, atol=1e-5)

    # 校验通过 lora checkpoint 加载时 merge_lora=True 正确触发合并。
    raw_dir = tmp_path / "raw"
    write_synthetic_episode(raw_dir, seed=0, num_steps=3, num_drones=1, robot_res=32, drone_res=16)
    enc_train = _make_tiny_encoder()
    cfg = Config(
        sim=SimConfig(robot_res=32, drone_res=16, steps=3, n_drones=1),
        data=DataConfig(raw_dir=str(raw_dir), feats_dir=str(tmp_path / "feats")),
        encoder=EncoderConfig(id=enc_train.encoder_id, res=32),
        model=ModelConfig(dim=16, depth=1, heads=4, patch=8),
        train=TrainConfig(
            batch=1,
            lr=1e-2,
            ema=0.9,
            steps=2,
            log_every=1,
            save_every=2,
            lpips_weight=0.0,
            meanflow_variant="emf",
            lora_r=4,
            lora_alpha=8,
            lora_grad_checkpointing=False,
        ),
    )
    ckpt = run_train(
        cfg,
        "lora",
        tmp_path / "runs" / "lora",
        lpips_fn=_mock_lpips,
        encoder=enc_train,
        device=torch.device("cpu"),
    )

    enc_reload = _make_tiny_encoder()
    bundle = load_checkpoint_bundle(ckpt, encoder=enc_reload, merge_lora=True, device=torch.device("cpu"))
    assert bundle.encoder is not None and bundle.encoder.lora_merged is True

    enc_bench = _make_tiny_encoder()
    bench_rep = benchmark_latency(
        cfg,
        checkpoint_path=ckpt,
        steps_list=[1],
        warmup=1,
        iters=1,
        include_encoder=True,
        merge_lora=True,
        encoder=enc_bench,
        device=torch.device("cpu"),
    )
    assert bench_rep.lora_merged is True and bench_rep.encoder_stats is not None


def test_grad_accum_and_p_drop_annealing_and_config_parsing(tmp_path: Path) -> None:
    """校验 grad_accum_steps、p_drop 余弦退火及 optional float 科学计数法解析。"""
    yaml_path = tmp_path / "m8.yaml"
    yaml_path.write_text("train:\n  grad_accum_steps: 2\n  p_drop_end: 5e-2\n", encoding="utf-8")
    parsed = load_config(yaml_path)
    assert parsed.train.grad_accum_steps == 2 and parsed.train.p_drop_end == pytest.approx(0.05)

    assert p_drop_at_step(1, 5, 0.2, 0.05) == pytest.approx(0.2)
    assert p_drop_at_step(3, 5, 0.2, 0.05) == pytest.approx(0.125)
    assert p_drop_at_step(5, 5, 0.2, 0.05) == pytest.approx(0.05)

    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    write_synthetic_episode(raw_dir, seed=0, num_steps=4, num_drones=1, robot_res=32, drone_res=16)
    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32)
    fake_enc = DeterministicFakeEncoder(encoder_id=enc_cfg.id, input_res=enc_cfg.res)
    cache_features(
        raw_dir, feature_cache_dir(feats_root, enc_cfg), fake_enc, enc_cfg, batch_size=4, device=torch.device("cpu")
    )

    cfg = Config(
        sim=SimConfig(robot_res=32, drone_res=16, steps=4, n_drones=1),
        data=DataConfig(raw_dir=str(raw_dir), feats_dir=str(feats_root)),
        encoder=enc_cfg,
        model=ModelConfig(dim=16, depth=1, heads=4, patch=8, p_drop=0.2),
        train=TrainConfig(
            batch=1,
            grad_accum_steps=2,
            lr=1e-2,
            ema=0.9,
            steps=3,
            log_every=1,
            save_every=3,
            lpips_weight=0.1,
            meanflow_variant="emf",
            meanflow_use_prev=True,
            p_drop_end=0.05,
        ),
    )
    run_dir = tmp_path / "runs" / "mf_accum"
    ckpt = run_train(cfg, "meanflow", run_dir, lpips_fn=_mock_lpips, device=torch.device("cpu"))
    assert ckpt.exists()
    logs = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(logs) == 3
    assert logs[0]["p_drop"] == pytest.approx(0.2, abs=1e-4)
    assert logs[-1]["p_drop"] == pytest.approx(0.05, abs=1e-4)


def test_interactive_sim_loop_and_headless_live_viewer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """InteractiveSimLoop 支持实时改机位且不调用 mj_step；无头 12 步滚动含回环无异常。"""
    step_mock = Mock(side_effect=AssertionError("交互仿真不得调用 mj_step"))
    monkeypatch.setattr(mujoco, "mj_step", step_mock)

    sim_cfg = SimConfig(robot_res=32, drone_res=32, steps=4, n_drones=1, max_resamples=30)
    with InteractiveSimLoop(0, sim_cfg, drone_index=0) as sim_loop:
        f0 = sim_loop.next_frame(advance=True)
        assert f0.step == 0 and f0.robot_rgb.shape == (4, 32, 32, 3) and f0.drone_rgb.shape == (32, 32, 3)
        f_paused_offset = sim_loop.next_frame(
            offset=DronePoseOffset(delta_distance=-0.3, delta_azimuth_deg=25.0),
            advance=False,
        )
        assert f_paused_offset.step == 0
        assert not np.allclose(f_paused_offset.T_W_Cdrone, f0.T_W_Cdrone, atol=1e-3)
        assert not np.array_equal(f_paused_offset.drone_rgb, f0.drone_rgb)
    assert step_mock.call_count == 0

    # 用假编码器 + tiny MeanFlow checkpoint 测无头实时预览闭环（含路线回环重置与改机位）。
    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    write_synthetic_episode(raw_dir, seed=0, num_steps=4, num_drones=1, robot_res=32, drone_res=32)
    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32)
    fake_enc = DeterministicFakeEncoder(encoder_id=enc_cfg.id, input_res=enc_cfg.res)
    cache_features(
        raw_dir, feature_cache_dir(feats_root, enc_cfg), fake_enc, enc_cfg, batch_size=4, device=torch.device("cpu")
    )
    cfg = Config(
        sim=sim_cfg,
        data=DataConfig(raw_dir=str(raw_dir), feats_dir=str(feats_root)),
        encoder=enc_cfg,
        model=ModelConfig(dim=16, depth=1, heads=4, patch=8),
        train=TrainConfig(
            batch=2,
            lr=1e-2,
            ema=0.9,
            steps=2,
            log_every=1,
            save_every=2,
            lpips_weight=0.0,
            meanflow_variant="emf",
            meanflow_use_prev=True,
        ),
        eval=EvalConfig(steps=[1, 2], warmup=1, iters=1, rollout_steps=3),
    )
    ckpt = run_train(cfg, "meanflow", tmp_path / "runs" / "mf", lpips_fn=_mock_lpips, device=torch.device("cpu"))

    # 直接验证 LiveInferenceSession 暂停帧更新与回环重置行为。
    session = LiveInferenceSession(cfg, ckpt, encoder=fake_enc, device=torch.device("cpu"))
    with InteractiveSimLoop(0, sim_cfg, drone_index=0) as sim_loop:
        for _ in range(5):  # 走过 step 0..3 再回到 0 触发回环重置
            pred_rgb, infer_ms = session.predict(sim_loop.next_frame(advance=True), sample_steps=2)
            assert pred_rgb.shape == (32, 32, 3) and pred_rgb.dtype == np.uint8 and math.isfinite(infer_ms)

    out_dir = tmp_path / "viewer_headless"
    report = run_viewer_headless(
        0,
        cfg,
        checkpoint_path=ckpt,
        sample_steps=2,
        num_steps=12,
        record_out=out_dir,
        encoder=fake_enc,
        device=torch.device("cpu"),
    )
    assert report["num_steps"] == 12
    assert (out_dir / "viewer_headless_report.json").exists()
    saved = report["saved_frames"]
    assert isinstance(saved, list) and len(saved) >= 3
    with Image.open(saved[0]) as img:
        assert img.width > 500 and img.height > 200


def test_sim_module_does_not_import_torch() -> None:
    """严守 ARCH §3：导入 rvz.sim 全子模块不得间接引入 torch。"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, rvz.sim.layout, rvz.sim.scene, rvz.sim.rig, rvz.sim.record; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"rvz.sim 导入了 torch：{proc.stderr}"


def test_cli_viewer_headless_and_bench_merge_lora_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验 viewer --headless-steps 与 bench --merge-lora 参数调度正确。"""
    headless = Mock(
        return_value={
            "num_steps": 10,
            "mean_infer_ms": 12.5,
            "fps": 80.0,
            "peak_cuda_mb": None,
            "rss_early_mb": 100.0,
            "rss_late_mb": 100.0,
        }
    )
    monkeypatch.setattr(cli, "run_viewer_headless", headless)
    assert (
        cli.main(
            [
                "viewer",
                "--config",
                "configs/linux_v2_m8.yaml",
                "--checkpoint",
                "runs/m8/ckpt/latest.pt",
                "--steps",
                "2",
                "--headless-steps",
                "10",
                "--record-out",
                "runs/v_out",
            ]
        )
        == 0
    )
    assert headless.call_args.kwargs["sample_steps"] == 2
    assert headless.call_args.kwargs["num_steps"] == 10
    assert headless.call_args.kwargs["record_out"] == "runs/v_out"

    bench_mock = Mock()
    bench_mock.return_value.stage = "lora"
    bench_mock.return_value.platform = "linux"
    bench_mock.return_value.device_name = "cpu"
    bench_mock.return_value.device = "cpu"
    bench_mock.return_value.params = 100
    bench_mock.return_value.batch_size = 1
    bench_mock.return_value.warmup = 1
    bench_mock.return_value.iters = 1
    bench_mock.return_value.encoder_stats = None
    bench_mock.return_value.results = []
    monkeypatch.setattr(cli, "benchmark_latency", bench_mock)
    assert cli.main(["bench", "--checkpoint", "runs/lora/ckpt/latest.pt", "--merge-lora", "--steps", "1"]) == 0
    assert bench_mock.call_args.kwargs["merge_lora"] is True


def test_hourglass_generator_prev_warmstart_and_emf(tmp_path: Path) -> None:
    """校验 Hourglass DiT 的 fm -> meanflow(use_prev=True) 热启动、pMF JVP 与 EMF 及旧 state_dict 兼容。"""
    from rvz.models.generator import Generator

    flat_gen = Generator(12, 4, 32, 32, patch=8, dim=16, depth=3, heads=4, hourglass_shallow=0)
    assert "hourglass_shallow" not in flat_gen.model_meta()
    assert not any(k.startswith("hg_") for k in flat_gen.state_dict())

    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    write_synthetic_episode(raw_dir, seed=0, num_steps=4, num_drones=1, robot_res=32, drone_res=32)
    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32)
    fake_enc = DeterministicFakeEncoder(encoder_id=enc_cfg.id, input_res=enc_cfg.res)
    cache_features(
        raw_dir, feature_cache_dir(feats_root, enc_cfg), fake_enc, enc_cfg, batch_size=4, device=torch.device("cpu")
    )
    cfg = Config(
        sim=SimConfig(robot_res=32, drone_res=32, steps=4, n_drones=1),
        data=DataConfig(raw_dir=str(raw_dir), feats_dir=str(feats_root)),
        encoder=enc_cfg,
        model=ModelConfig(dim=16, depth=3, heads=4, patch=8, hourglass_shallow=1),
        train=TrainConfig(
            batch=2,
            lr=1e-2,
            ema=0.9,
            steps=2,
            log_every=1,
            save_every=2,
            lpips_weight=0.0,
            meanflow_variant="pmf",
            meanflow_use_prev=True,
        ),
    )
    fm_ckpt = run_train(cfg, "fm", tmp_path / "runs" / "hg_fm", lpips_fn=_mock_lpips, device=torch.device("cpu"))
    mf_ckpt = run_train(
        cfg,
        "meanflow",
        tmp_path / "runs" / "hg_mf",
        init_from=fm_ckpt,
        lpips_fn=_mock_lpips,
        device=torch.device("cpu"),
    )
    bundle = load_checkpoint_bundle(mf_ckpt, device=torch.device("cpu"))
    assert isinstance(bundle.model, Generator) and bundle.model.hourglass_shallow == 1 and bundle.model.use_prev is True
