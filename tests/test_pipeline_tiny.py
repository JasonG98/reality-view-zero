"""端到端小集成测试：真实 MuJoCo 生成 → 假编码器缓存 → 2 步训练 → 基线评估（不联网、不下载模型）。"""

import math
from pathlib import Path

import torch

from fakes import DeterministicFakeEncoder
from rvz.config import Config, DataConfig, EncoderConfig, ModelConfig, SimConfig, TrainConfig
from rvz.data.features import cache_features, feature_cache_dir
from rvz.evaluate.bench import benchmark_latency
from rvz.evaluate.metrics import (
    evaluate_checkpoint,
    evaluate_checkpoint_multi_steps,
    evaluate_copy_nearest_cam,
)
from rvz.evaluate.report import sample_checkpoint, sample_rollout_checkpoint
from rvz.evaluate.rollout import evaluate_rollout
from rvz.sim.record import generate_many
from rvz.train.loop import run as run_train


def _mock_lpips(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean(dim=(1, 2, 3))


def test_pipeline_tiny_sim_cache_regress_eval(tmp_path: Path) -> None:
    """串联 sim.record → data.features → data.dataset → train(regress) → evaluate 全链路。"""
    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    sim_cfg = SimConfig(robot_res=48, drone_res=32, steps=4, n_drones=2, max_resamples=30)
    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32)
    cfg = Config(
        sim=sim_cfg,
        data=DataConfig(raw_dir=str(raw_dir), feats_dir=str(feats_root)),
        encoder=enc_cfg,
        model=ModelConfig(dim=16, depth=1, heads=4, patch=8),
        train=TrainConfig(batch=2, lr=1e-2, ema=0.9, seed=0, steps=2, log_every=1, save_every=2, lpips_weight=0.1),
    )

    # 1. 真实 MuJoCo 录制 1 个 train 与 1 个 val episode。
    generate_many([0, 10000], sim_cfg, raw_dir, workers=1)
    assert (raw_dir / "ep_000000.npz").exists()
    assert (raw_dir / "ep_010000.npz").exists()

    # 2. 用假编码器离线缓存特征并验证幂等。
    cache_dir = feature_cache_dir(feats_root, enc_cfg)
    encoder = DeterministicFakeEncoder(encoder_id=enc_cfg.id, input_res=enc_cfg.res)
    first = cache_features(raw_dir, cache_dir, encoder, enc_cfg, batch_size=4, device=torch.device("cpu"))
    second = cache_features(raw_dir, cache_dir, encoder, enc_cfg, batch_size=4, device=torch.device("cpu"))
    assert first == {"total": 2, "cached": 2, "skipped": 0}
    assert second == {"total": 2, "cached": 0, "skipped": 2}

    # 3. 跑 2 步 regress 训练并导出 checkpoint。
    run_dir = tmp_path / "runs" / "regress_tiny"
    ckpt_path = run_train(cfg, "regress", run_dir, lpips_fn=_mock_lpips, device=torch.device("cpu"))
    assert ckpt_path.exists()
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "log.jsonl").exists()

    # 4. 在真实 MuJoCo 生成的 val episode 上评估两个 M2 基线。
    nearest_dir = tmp_path / "runs" / "eval_nearest"
    nearest = evaluate_copy_nearest_cam(
        cfg, split="val", out_dir=nearest_dir, lpips_metric=_mock_lpips, device=torch.device("cpu")
    )
    assert nearest.num_samples == (sim_cfg.steps - 1) * sim_cfg.n_drones
    assert (nearest_dir / "report.json").exists()
    assert all(math.isfinite(v) for v in (nearest.lpips.mean, nearest.psnr.mean, nearest.ssim.mean))

    regress_dir = tmp_path / "runs" / "eval_regress"
    reg = evaluate_checkpoint(
        ckpt_path,
        cfg,
        split="val",
        out_dir=regress_dir,
        use_ema=True,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert reg.num_samples == (sim_cfg.steps - 1) * sim_cfg.n_drones
    assert (regress_dir / "report.json").exists()
    assert all(math.isfinite(v) for v in (reg.lpips.mean, reg.psnr.mean, reg.ssim.mean))

    # 5. 跑 2 步 fm 训练 → 采样对比图 → 在 val 上 2 步采样评估。
    fm_run_dir = tmp_path / "runs" / "fm_tiny"
    fm_ckpt = run_train(cfg, "fm", fm_run_dir, lpips_fn=_mock_lpips, device=torch.device("cpu"))
    assert fm_ckpt.exists()

    fm_sample_dir = tmp_path / "runs" / "sample_fm"
    sample_outputs = sample_checkpoint(
        fm_ckpt,
        cfg,
        seed=10000,
        step=1,
        drone_index=0,
        steps=2,
        out_dir=fm_sample_dir,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert sample_outputs["comparison"].exists()

    fm_eval_dir = tmp_path / "runs" / "eval_fm"
    fm_report = evaluate_checkpoint(
        fm_ckpt,
        cfg,
        split="val",
        out_dir=fm_eval_dir,
        use_ema=True,
        steps=2,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert fm_report.name == "fm" and fm_report.sample_steps == 2
    assert fm_report.num_samples == (sim_cfg.steps - 1) * sim_cfg.n_drones
    assert all(math.isfinite(v) for v in (fm_report.lpips.mean, fm_report.psnr.mean, fm_report.ssim.mean))

    # 6. 从 fm 热启动跑 2 步 fm_rec 训练 → 3 步滚动评估（fm vs fm_rec）→ 导出滚动对比条带图。
    rec_run_dir = tmp_path / "runs" / "fm_rec_tiny"
    rec_ckpt = run_train(
        cfg,
        "fm_rec",
        rec_run_dir,
        init_from=fm_ckpt,
        lpips_fn=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert rec_ckpt.exists()
    rec_payload = torch.load(rec_ckpt, map_location="cpu", weights_only=True)
    assert rec_payload["stage"] == "fm_rec" and rec_payload["model_meta"]["use_prev"] is True

    fm_rollout = evaluate_rollout(
        fm_ckpt,
        cfg,
        split="val",
        out_dir=tmp_path / "runs" / "rollout_fm",
        steps=2,
        rollout_steps=3,
        start_step=1,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    rec_rollout = evaluate_rollout(
        rec_ckpt,
        cfg,
        split="val",
        out_dir=tmp_path / "runs" / "rollout_fm_rec",
        steps=2,
        rollout_steps=3,
        start_step=1,
        prev_noise_infer=0.15,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert fm_rollout.name == "fm" and fm_rollout.prev_noise_infer is None
    assert rec_rollout.name == "fm_rec" and rec_rollout.prev_noise_infer == 0.15
    assert len(rec_rollout.per_step) == 3 and rec_rollout.num_trajectories == sim_cfg.n_drones
    assert math.isfinite(rec_rollout.drift_ratio)
    assert (tmp_path / "runs" / "rollout_fm_rec" / "rollout_report.json").exists()

    strip_out = sample_rollout_checkpoint(
        rec_ckpt,
        cfg,
        seed=10000,
        start_step=1,
        drone_index=0,
        rollout_steps=3,
        steps=2,
        out_dir=tmp_path / "runs" / "sample_rollout_fm_rec",
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert strip_out["strip"].exists() and strip_out["metrics"].exists()

    # 7. 从 fm 热启动跑 2 步 meanflow（pmf 与 emf）→ 多步评估（1, 2 步）→ 少步采样 → bench 测速。
    for variant in ("pmf", "emf"):
        mf_cfg = Config(
            sim=cfg.sim,
            data=cfg.data,
            encoder=cfg.encoder,
            model=cfg.model,
            train=TrainConfig(
                batch=2,
                lr=1e-2,
                ema=0.9,
                seed=0,
                steps=2,
                log_every=1,
                save_every=2,
                lpips_weight=0.1,
                meanflow_variant=variant,  # type: ignore[arg-type]
            ),
        )
        mf_ckpt = run_train(
            mf_cfg,
            "meanflow",
            tmp_path / "runs" / f"mf_{variant}",
            init_from=fm_ckpt,
            lpips_fn=_mock_lpips,
            device=torch.device("cpu"),
        )
        assert mf_ckpt.exists()
        mf_payload = torch.load(mf_ckpt, map_location="cpu", weights_only=True)
        assert mf_payload["stage"] == "meanflow" and mf_payload["meanflow_variant"] == variant

    mf_pmf_ckpt = tmp_path / "runs" / "mf_pmf" / "ckpt" / "latest.pt"
    mf_eval_dir = tmp_path / "runs" / "eval_mf_multi"
    mf_reports = evaluate_checkpoint_multi_steps(
        mf_pmf_ckpt,
        cfg,
        steps_list=[1, 2],
        split="val",
        out_dir=mf_eval_dir,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert [rep.sample_steps for rep in mf_reports] == [1, 2]
    assert all(rep.name == "meanflow" and math.isfinite(rep.lpips.mean) for rep in mf_reports)
    assert (mf_eval_dir / "report.json").exists()
    assert (mf_eval_dir / "report_steps_1.json").exists() and (mf_eval_dir / "report_steps_2.json").exists()

    mf_sample = sample_checkpoint(
        mf_pmf_ckpt,
        cfg,
        seed=10000,
        step=1,
        drone_index=0,
        steps=2,
        out_dir=tmp_path / "runs" / "sample_mf",
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert mf_sample["comparison"].exists()

    bench_rep = benchmark_latency(
        cfg,
        checkpoint_path=mf_pmf_ckpt,
        steps_list=[1, 2],
        warmup=1,
        iters=2,
        out_dir=tmp_path / "runs" / "bench_mf",
        device=torch.device("cpu"),
    )
    assert bench_rep.stage == "meanflow" and [item.steps for item in bench_rep.results] == [1, 2]
