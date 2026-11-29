"""v2-M10 360° 自由机位、视角象限分桶、Self-Forcing 与长程滚动评估测试。"""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fakes import DeterministicFakeEncoder, write_synthetic_episode
from rvz.config import Config, DataConfig, EncoderConfig, EvalConfig, ModelConfig, SimConfig, TrainConfig, load_config
from rvz.data.dataset import EpisodeDataset, RolloutWindowDataset, collate_rollout_windows
from rvz.data.features import cache_features, feature_cache_dir
from rvz.evaluate.buckets import SampleBucketMeta, aggregate_buckets
from rvz.evaluate.charts import plot_drift_curves
from rvz.evaluate.metrics import evaluate_checkpoint
from rvz.evaluate.report import build_report, sample_rollout_checkpoint
from rvz.evaluate.rollout import evaluate_rollout
from rvz.geometry import relative
from rvz.sim.record import generate_episode
from rvz.train.loop import run as run_train


def _fake_lpips(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean(dim=(1, 2, 3))


def test_free360_tri_quadrant_and_reprojection() -> None:
    cfg_free = SimConfig(
        robot_res=48,
        drone_res=48,
        steps=10,
        n_drones=3,
        max_resamples=60,
        drone_mode="free_360",
        drone_distance_min=1.3,
        drone_distance_max=2.5,
        drone_height_min=0.3,
        drone_height_max=1.8,
        drone_elevation_min_deg=-45.0,
        drone_elevation_max_deg=-10.0,
        drone_orbit_speed_max_deg_s=25.0,
        randomize_scene=True,
        num_static_props=4,
        num_dynamic_actors=2,
        record_fg_mask=True,
    )
    ep = generate_episode(11, cfg_free)
    meta = json.loads(str(ep["meta_json"]))
    assert float(meta["max_reprojection_error_px"]) <= 2.0

    azimuths: list[float] = []
    T_W_B = ep["T_W_B"]
    T_W_Cdrone = ep["T_W_Cdrone"]
    assert isinstance(T_W_B, np.ndarray) and isinstance(T_W_Cdrone, np.ndarray)
    for m in range(3):
        T_B_C = relative(T_W_B[0], T_W_Cdrone[0, m])
        azimuths.append(math.degrees(math.atan2(float(T_B_C[1, 3]), float(T_B_C[0, 3]))))
    assert any(abs(az) >= 135.0 for az in azimuths)
    assert any(45.0 <= abs(az) < 135.0 for az in azimuths)
    assert any(abs(az) < 45.0 for az in azimuths)

    ep_rear = generate_episode(11, replace(cfg_free, drone_mode="rear"))
    T_W_B_r = ep_rear["T_W_B"]
    T_W_C_r = ep_rear["T_W_Cdrone"]
    assert isinstance(T_W_B_r, np.ndarray) and isinstance(T_W_C_r, np.ndarray)
    rear_az = math.degrees(
        math.atan2(
            float(relative(T_W_B_r[0], T_W_C_r[0, 0])[1, 3]),
            float(relative(T_W_B_r[0], T_W_C_r[0, 0])[0, 3]),
        )
    )
    assert abs(rear_az) >= 165.0


def test_conditional_view_quadrant_bucket_and_window_dataset(tmp_path: Path) -> None:
    rear_only = [
        SampleBucketMeta(1.5, 0.9, 1.0, False, False, None),
        SampleBucketMeta(1.9, 1.1, 3.0, False, False, None),
    ]
    b4 = aggregate_buckets(rear_only, [0.2, 0.3], [20.0, 19.0], [0.7, 0.6])
    assert "view_quadrant" not in b4

    mixed = [
        SampleBucketMeta(1.5, 0.9, 1.0, False, False, 175.0),
        SampleBucketMeta(1.5, 0.9, 1.0, False, False, 90.0),
        SampleBucketMeta(1.5, 0.9, 1.0, False, False, 10.0),
    ]
    b5 = aggregate_buckets(mixed, [0.2, 0.3, 0.4], [20.0, 19.0, 18.0], [0.7, 0.6, 0.5])
    assert set(b5["view_quadrant"]) == {"rear(|az|>=135deg)", "side(45-135deg)", "front_oblique(<45deg)"}
    assert b5["view_quadrant"]["front_oblique(<45deg)"].count == 1

    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    write_synthetic_episode(raw_dir, seed=0, num_steps=8, num_drones=2, robot_res=32, drone_res=32)
    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32)
    feats_dir = feature_cache_dir(feats_root, enc_cfg)
    cache_features(
        raw_dir,
        feats_dir,
        DeterministicFakeEncoder(encoder_id=enc_cfg.id, input_res=32),
        enc_cfg,
        device=torch.device("cpu"),
    )
    ds = EpisodeDataset(raw_dir, enc_cfg, cache_dir=feats_dir, ctx_offsets=(-4, -1, 0))
    win_ds = RolloutWindowDataset(ds, window_len=4)
    windows = [win_ds[0], win_ds[1]]
    batched = collate_rollout_windows(windows)
    assert len(batched) == 4 and batched[0].tgt_rgb.shape == (2, 3, 32, 32)
    assert -180.0 <= ds.sample_view_azimuth_deg(0) <= 180.0


def test_selfforcing_train_long_rollout_charts_and_config(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    for seed in (0, 10000):
        ep = write_synthetic_episode(raw_dir, seed=seed, num_steps=20, num_drones=1, robot_res=32, drone_res=32)
        ep["fg_mask"][:, :, 4:24, 4:24] = 2
        np.savez(raw_dir / f"ep_{seed:06d}.npz", **ep)
    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32)
    feats_dir = feature_cache_dir(feats_root, enc_cfg)
    cache_features(
        raw_dir,
        feats_dir,
        DeterministicFakeEncoder(encoder_id=enc_cfg.id, input_res=32),
        enc_cfg,
        device=torch.device("cpu"),
    )

    cfg = Config(
        sim=SimConfig(robot_res=32, drone_res=32, steps=20, n_drones=1, drone_mode="free_360"),
        data=DataConfig(
            raw_dir=str(raw_dir), feats_dir=str(feats_root), max_cached_episodes=4, ctx_offsets=[-4, -1, 0]
        ),
        encoder=enc_cfg,
        model=ModelConfig(dim=32, depth=4, heads=4, patch=8, hourglass_shallow=1, p_drop=0.0),
        train=TrainConfig(
            batch=2,
            grad_accum_steps=1,
            num_workers=0,
            steps=3,
            save_every=3,
            log_every=1,
            seed=0,
            meanflow_variant="emf",
            meanflow_use_prev=True,
            self_forcing_prob=1.0,
            self_forcing_rollout_len=3,
            self_forcing_sample_steps=2,
            temporal_diff_weight=0.05,
        ),
        eval=EvalConfig(steps=[1, 2], rollout_steps=16),
    )
    ckpt = run_train(cfg, "meanflow", tmp_path / "sf_run", lpips_fn=_fake_lpips, device=torch.device("cpu"))
    eval_rep = evaluate_checkpoint(
        ckpt,
        cfg,
        split="val",
        steps=2,
        max_samples=4,
        out_dir=tmp_path / "eval_val",
        lpips_metric=_fake_lpips,
        device=torch.device("cpu"),
    )
    assert eval_rep.foreground_metrics is not None

    rollout_rep = evaluate_rollout(
        ckpt,
        cfg,
        split="val",
        steps=2,
        rollout_steps=16,
        drift_threshold=1.25,
        out_dir=tmp_path / "rollout16",
        lpips_metric=_fake_lpips,
        device=torch.device("cpu"),
    )
    assert rollout_rep.rollout_steps == 16 and rollout_rep.drift_threshold == 1.25

    strip_out = sample_rollout_checkpoint(
        ckpt,
        cfg,
        seed=10000,
        start_step=1,
        rollout_steps=16,
        steps=2,
        out_dir=tmp_path / "strip16",
        lpips_metric=_fake_lpips,
        device=torch.device("cpu"),
    )
    strip_metrics = json.loads(strip_out["metrics"].read_text(encoding="utf-8"))
    assert len(strip_metrics["per_step"]) == 16
    with Image.open(strip_out["strip"]) as strip_img:
        assert strip_img.width <= 56 + 10 * 128

    chart_path = plot_drift_curves(
        [("sf", [0.25 - 0.001 * i for i in range(30)])],
        tmp_path / "drift30.png",
        title="30-Step Drift",
    )
    assert chart_path.exists()

    rep_out = build_report(
        {
            "title": "M10 Smoke",
            "main_table": [{"label": "sf", "path": str(tmp_path / "eval_val" / "report.json")}],
            "rollouts": [{"label": "sf K=16", "path": str(tmp_path / "rollout16" / "rollout_report.json")}],
        },
        tmp_path / "rep_out",
    )
    summary_text = rep_out["summary_md"].read_text(encoding="utf-8")
    assert "Foreground Metrics" in summary_text and "Rollout Drift & Temporal Flicker" in summary_text

    loaded = load_config("configs/linux_v2_m10.yaml")
    assert loaded.sim.drone_mode == "free_360" and loaded.sim.steps == 50
