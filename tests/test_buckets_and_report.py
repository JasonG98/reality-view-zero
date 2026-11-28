"""M7 四维分桶、时序闪烁、消融评估与综合报告汇总测试（离线 CPU）。"""

import json
import math
from pathlib import Path

import torch
from PIL import Image

from fakes import DeterministicFakeEncoder, write_synthetic_episode
from rvz import cli
from rvz.config import Config, DataConfig, EncoderConfig, EvalConfig, ModelConfig, SimConfig, TrainConfig
from rvz.data.features import cache_features, feature_cache_dir
from rvz.evaluate.bench import benchmark_latency
from rvz.evaluate.buckets import SampleBucketMeta, aggregate_buckets, bucketize
from rvz.evaluate.metrics import evaluate_checkpoint, evaluate_copy_nearest_cam
from rvz.evaluate.report import build_report, sample_checkpoint
from rvz.evaluate.rollout import evaluate_rollout, temporal_flicker
from rvz.train.loop import run as run_train


def _mock_lpips(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean(dim=(1, 2, 3))


def test_bucketize_boundaries_and_empty_bucket_aggregation() -> None:
    """验证 SPEC §7.3 四维分桶边界、优先级与零样本桶聚合契约。"""
    near = SampleBucketMeta(
        distance_m=1.25, height_m=0.65, step_yaw_deg=1.0, spring_arm_shortened=True, occlusion_hidden=False
    )
    mid = SampleBucketMeta(
        distance_m=1.60, height_m=0.90, step_yaw_deg=3.5, spring_arm_shortened=False, occlusion_hidden=False
    )
    far = SampleBucketMeta(
        distance_m=2.05, height_m=1.20, step_yaw_deg=8.0, spring_arm_shortened=True, occlusion_hidden=True
    )

    assert bucketize(near) == {
        "distance": "near(<1.40m)",
        "height": "low(<0.80m)",
        "yaw_rate": "straight(<2deg)",
        "rig_state": "spring_arm_shortened",
    }
    assert bucketize(mid) == {
        "distance": "mid(1.40-1.80m)",
        "height": "mid(0.80-1.05m)",
        "yaw_rate": "gentle(2-6deg)",
        "rig_state": "normal",
    }
    assert bucketize(far)["rig_state"] == "occlusion_hidden"

    agg = aggregate_buckets([near, mid], [0.15, 0.25], [22.0, 20.0], [0.75, 0.65])
    assert agg["distance"]["near(<1.40m)"].count == 1
    assert agg["distance"]["far(>=1.80m)"].count == 0
    assert agg["distance"]["far(>=1.80m)"].lpips is None
    assert agg["rig_state"]["occlusion_hidden"].count == 0


def test_temporal_flicker_zero_and_monotonic() -> None:
    """完美预测的时序闪烁误差为 0，高频抖动使比值 >1，过平滑使比值 <1。"""
    tgts = [torch.full((2, 3, 16, 16), 0.05 * k) for k in range(4)]
    l1_perfect, ratio_perfect = temporal_flicker(tgts, tgts)
    assert l1_perfect == 0.0 and abs(ratio_perfect - 1.0) < 1e-5

    jitter = [t + (0.15 if idx % 2 == 0 else -0.15) for idx, t in enumerate(tgts)]
    l1_jitter, ratio_jitter = temporal_flicker(jitter, tgts)
    assert l1_jitter > 0.25 and ratio_jitter > 4.0

    frozen = [tgts[0] for _ in tgts]
    l1_frozen, ratio_frozen = temporal_flicker(frozen, tgts)
    assert l1_frozen > 0.04 and ratio_frozen == 0.0


def test_m7_buckets_ablations_rollout_drop_cams_and_build_report(tmp_path: Path) -> None:
    """端到端离线验证 M7：分桶评估、评估期消融、丢相机滚动闪烁与 rvz report 汇总产出。"""
    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    write_synthetic_episode(raw_dir, seed=0, num_steps=4, num_drones=1, robot_res=32, drone_res=16)
    write_synthetic_episode(raw_dir, seed=10000, num_steps=4, num_drones=1, robot_res=32, drone_res=16)
    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32)
    fake_enc = DeterministicFakeEncoder(encoder_id=enc_cfg.id, input_res=enc_cfg.res)
    cache_features(
        raw_dir, feature_cache_dir(feats_root, enc_cfg), fake_enc, enc_cfg, batch_size=4, device=torch.device("cpu")
    )

    cfg = Config(
        sim=SimConfig(robot_res=32, drone_res=16, steps=4, n_drones=1),
        data=DataConfig(raw_dir=str(raw_dir), feats_dir=str(feats_root)),
        encoder=enc_cfg,
        model=ModelConfig(dim=16, depth=1, heads=4, patch=8, p_drop=0.15),
        train=TrainConfig(
            batch=2,
            lr=1e-2,
            ema=0.9,
            steps=2,
            log_every=1,
            save_every=2,
            lpips_weight=0.1,
            meanflow_variant="emf",
            meanflow_use_prev=True,
        ),
        eval=EvalConfig(steps=[1, 2], warmup=1, iters=2, rollout_steps=3),
    )
    ckpt = run_train(cfg, "meanflow", tmp_path / "runs" / "mf", lpips_fn=_mock_lpips, device=torch.device("cpu"))

    # 训练期消融开关也能正常收敛执行。
    ab_cfg = Config(
        sim=cfg.sim,
        data=cfg.data,
        encoder=cfg.encoder,
        model=cfg.model,
        train=TrainConfig(
            batch=2,
            lr=1e-2,
            ema=0.9,
            steps=2,
            log_every=1,
            save_every=2,
            lpips_weight=0.0,
            ablation_no_pose=True,
            ablation_no_time=True,
        ),
    )
    ab_ckpt = run_train(ab_cfg, "fm", tmp_path / "runs" / "fm_ab", lpips_fn=_mock_lpips, device=torch.device("cpu"))
    assert ab_ckpt.exists()

    nearest_dir = tmp_path / "runs" / "eval_nearest"
    nearest = evaluate_copy_nearest_cam(
        cfg,
        split="val",
        out_dir=nearest_dir,
        compute_buckets=True,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert nearest.buckets is not None and "distance" in nearest.buckets

    eval_dir = tmp_path / "runs" / "eval_mf"
    rep = evaluate_checkpoint(
        ckpt,
        cfg,
        split="val",
        steps=2,
        compute_buckets=True,
        out_dir=eval_dir,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert rep.buckets is not None and set(rep.buckets) == {"distance", "height", "yaw_rate", "rig_state"}

    ab_eval_dir = tmp_path / "runs" / "eval_mf_nopose"
    rep_nopose = evaluate_checkpoint(
        ckpt,
        cfg,
        split="val",
        steps=2,
        ablation="no_pose",
        out_dir=ab_eval_dir,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert rep_nopose.ablation == "no_pose" and math.isfinite(rep_nopose.lpips.mean)

    rollout_dir = tmp_path / "runs" / "rollout_mf"
    roll = evaluate_rollout(
        ckpt,
        cfg,
        split="val",
        steps=2,
        rollout_steps=3,
        drop_cams=1,
        out_dir=rollout_dir,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )
    assert roll.drop_cams == 1
    assert roll.temporal_flicker_l1 is not None and roll.temporal_flicker_ratio is not None

    bench_dir = tmp_path / "runs" / "bench"
    benchmark_latency(
        cfg,
        checkpoint_path=ckpt,
        steps_list=[1, 2],
        warmup=1,
        iters=2,
        include_encoder=True,
        encoder=fake_enc,
        out_dir=bench_dir,
        device=torch.device("cpu"),
    )
    bench_file = next(bench_dir.glob("bench_*.json"))

    sample_dir = tmp_path / "runs" / "sample_mf"
    sample_out = sample_checkpoint(
        ckpt,
        cfg,
        seed=10000,
        step=1,
        drone_index=0,
        steps=2,
        out_dir=sample_dir,
        lpips_metric=_mock_lpips,
        device=torch.device("cpu"),
    )

    manifest = {
        "title": "Tiny M7 Report",
        "main_table": [
            {"label": "copy_nearest", "path": str(nearest_dir / "report.json")},
            {"label": "mf_2step", "path": str(eval_dir / "report.json")},
        ],
        "ablations": [{"label": "mf_no_pose", "path": str(ab_eval_dir / "report.json")}],
        "buckets": [{"label": "mf_2step", "path": str(eval_dir / "report.json")}],
        "rollouts": [{"label": "mf_drop1", "path": str(rollout_dir / "rollout_report.json")}],
        "benchmarks": [{"label": "mf_rec", "path": str(bench_file)}],
        "pareto_points": [
            {"label": "1-step", "latency_ms": 9.4, "lpips": 0.15},
            {"label": "4-step", "latency_ms": 24.6, "lpips": 0.16},
        ],
        "qualitative_rows": [
            {
                "label": "ep10000",
                "columns": [
                    {"label": "Pred", "path": str(sample_out["pred"])},
                    {"label": "GT", "path": str(sample_out["gt"])},
                ],
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    out_report_dir = tmp_path / "runs" / "final_report"
    assert cli.main(["report", "--manifest", str(manifest_path), "--out", str(out_report_dir)]) == 0
    assert (out_report_dir / "report.json").exists()
    assert (out_report_dir / "summary.md").exists()
    for img_name in ("drift_curves.png", "pareto_steps.png", "qualitative_grid.png"):
        img_path = out_report_dir / img_name
        assert img_path.exists()
        with Image.open(img_path) as im:
            assert im.width > 100 and im.height > 100
    built = build_report(manifest, tmp_path / "runs" / "final_report_direct")
    assert built["summary_md"].exists()
