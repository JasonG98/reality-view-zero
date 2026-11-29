"""v2-M9 动态多物场景、schema v2/v3 兼容、S=3 多尺度上下文与前景评估测试。"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from fakes import DeterministicFakeEncoder, write_synthetic_episode
from rvz.config import Config, DataConfig, EncoderConfig, EvalConfig, ModelConfig, SimConfig, TrainConfig, load_config
from rvz.data.dataset import EpisodeDataset, make_dataset
from rvz.data.features import cache_features, feature_cache_dir
from rvz.data.schema import SCHEMA_VERSION, SCHEMA_VERSION_V2, validate_episode
from rvz.evaluate.bench import benchmark_latency
from rvz.evaluate.metrics import evaluate_checkpoint, evaluate_copy_nearest_cam
from rvz.models.encoder import FrozenEncoder
from rvz.models.generator import Generator, build_condition
from rvz.models.regress import RegressBaseline
from rvz.sim.record import InteractiveSimLoop, generate_episode
from rvz.sim.scene import build_scene
from rvz.train.loop import run as run_train


def _fake_lpips(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean(dim=(1, 2, 3))


def test_schema_v2_and_v3_validation(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    ep_v2 = write_synthetic_episode(raw_dir, seed=0, schema_version=SCHEMA_VERSION_V2)
    validate_episode(ep_v2)

    ep_v3 = write_synthetic_episode(raw_dir, seed=1, schema_version=SCHEMA_VERSION)
    ep_v3["fg_mask"] = np.array(
        np.where(np.arange(4 * 2 * 32 * 32).reshape(4, 2, 32, 32) % 7 == 0, 2, 0),
        dtype=np.uint8,
    )
    validate_episode(ep_v3)

    bad_mask = dict(ep_v3)
    bad_mask["fg_mask"] = np.full_like(ep_v3["fg_mask"], 3)
    with pytest.raises(ValueError, match="fg_mask"):
        validate_episode(bad_mask)

    bad_dyn = dict(ep_v3)
    bad_dyn["dynamic_poses"] = np.zeros((4, 1, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="最后一行"):
        validate_episode(bad_dyn)

    bad_rot = dict(ep_v3)
    bad_rot_poses = np.zeros((4, 1, 4, 4), dtype=np.float32)
    bad_rot_poses[..., 3, 3] = 1.0
    bad_rot["dynamic_poses"] = bad_rot_poses
    with pytest.raises(ValueError, match="旋转"):
        validate_episode(bad_rot)


def test_sim_randomization_deterministic_and_fg_mask() -> None:
    sim_cfg = SimConfig(
        robot_res=48,
        drone_res=48,
        steps=10,
        n_drones=2,
        max_resamples=30,
        randomize_scene=True,
        num_static_props=4,
        num_dynamic_actors=2,
        randomize_appearance=True,
        prop_style_set="in_dist",
        record_fg_mask=True,
    )
    _, scene_model = build_scene(7, sim_cfg)
    assert scene_model.body("robot").id != 1

    ep_a = generate_episode(7, sim_cfg)
    ep_b = generate_episode(7, sim_cfg)
    assert ep_a["fg_mask"].dtype == np.uint8
    assert ep_a["dynamic_poses"].shape == (10, 2, 4, 4)
    assert np.array_equal(ep_a["robot_rgb"], ep_b["robot_rgb"])
    assert np.array_equal(ep_a["fg_mask"], ep_b["fg_mask"])
    assert np.all(ep_a["fg_mask"] <= 2)
    assert int((ep_a["fg_mask"] > 0).sum()) > 0
    assert not np.allclose(ep_a["dynamic_poses"][0], ep_a["dynamic_poses"][-1])
    meta_a = json.loads(str(ep_a["meta_json"]))
    assert float(meta_a["max_reprojection_error_px"]) <= 2.0

    ep_ood = generate_episode(7, replace(sim_cfg, prop_style_set="ood"))
    assert not np.array_equal(ep_a["drone_rgb"], ep_ood["drone_rgb"])

    # seed=78 回归：动态推车不得堵死正后方跟随机位。
    ep_78 = generate_episode(
        78,
        replace(sim_cfg, num_static_props=6, max_resamples=100),
    )
    meta_78 = json.loads(str(ep_78["meta_json"]))
    assert float(meta_78["max_reprojection_error_px"]) <= 2.0

    with InteractiveSimLoop(7, sim_cfg) as sim_loop:
        frame0 = sim_loop.next_frame()
        frame1 = sim_loop.next_frame()
        assert frame0.step == 0 and frame1.step == 1
        assert frame1.robot_rgb.shape == (4, 48, 48, 3)


def test_dataset_multiscale_ctx_and_mixed_schema(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    write_synthetic_episode(raw_dir, seed=0, num_steps=6, schema_version=SCHEMA_VERSION_V2)
    write_synthetic_episode(raw_dir, seed=1, num_steps=6, schema_version=SCHEMA_VERSION)
    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32, pool_2x2=False)
    feats_dir = feature_cache_dir(feats_root, enc_cfg)
    fake_enc = DeterministicFakeEncoder(encoder_id=enc_cfg.id, input_res=32, patch_size=16, embed_dim=12)
    cache_features(raw_dir, feats_dir, fake_enc, enc_cfg, device=torch.device("cpu"))

    ds = EpisodeDataset(raw_dir, enc_cfg, cache_dir=feats_dir, seeds=[0, 1], ctx_offsets=(-4, -1, 0))
    # seed=0 为 v2 兼容，seed=1 为 v3；t=1 处 t-4 边界截断到 0。
    s_v2 = ds[0]
    s_v3 = ds[len(ds) // 2 + 1]
    assert s_v2.ctx_feats is not None and s_v2.ctx_feats.shape == (3, 4, 4, 12)
    assert s_v2.fg_mask is None
    assert s_v3.fg_mask is not None and s_v3.fg_mask.shape == (32, 32) and s_v3.fg_mask.dtype == torch.uint8


def test_m9_train_warmstart_fg_eval_and_bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    for seed in (0, 10000):
        ep = write_synthetic_episode(raw_dir, seed=seed, num_steps=6, robot_res=32, drone_res=32)
        mask = np.zeros_like(ep["fg_mask"])
        mask[:, :, 4:24, 4:24] = 1
        mask[:, :, 8:20, 8:20] = 2
        ep["fg_mask"] = mask
        np.savez(raw_dir / f"ep_{seed:06d}.npz", **ep)

    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32, pool_2x2=False)
    feats_dir = feature_cache_dir(feats_root, enc_cfg)
    fake_enc = DeterministicFakeEncoder(encoder_id=enc_cfg.id, input_res=32, patch_size=16, embed_dim=12)
    cache_features(raw_dir, feats_dir, fake_enc, enc_cfg, device=torch.device("cpu"))

    # 先训一个 M8 2 帧模型，再验证 _init_model_from_checkpoint 的 2->3 热启动、fg 评估与 bench。
    base_cfg = Config(
        sim=SimConfig(robot_res=32, drone_res=32, steps=6, n_drones=2),
        data=DataConfig(raw_dir=str(raw_dir), feats_dir=str(feats_root), max_cached_episodes=4, ctx_offsets=[-1, 0]),
        encoder=enc_cfg,
        model=ModelConfig(dim=32, depth=4, heads=4, patch=8, hourglass_shallow=1, p_drop=0.0),
        train=TrainConfig(batch=2, grad_accum_steps=1, num_workers=0, steps=2, save_every=2, log_every=1, seed=0),
        eval=EvalConfig(steps=[1, 2]),
    )
    m8_ckpt = run_train(base_cfg, "meanflow", tmp_path / "m8_run", lpips_fn=_fake_lpips, device=torch.device("cpu"))

    m9_cfg = replace(
        base_cfg,
        data=DataConfig(
            raw_dir=str(raw_dir),
            feats_dir=str(feats_root),
            max_cached_episodes=4,
            ctx_offsets=[-4, -1, 0],
        ),
        train=replace(base_cfg.train, steps=2, save_every=2, meanflow_use_prev=True, p_drop_end=0.0),
    )
    m9_ckpt = run_train(
        m9_cfg,
        "meanflow",
        tmp_path / "m9_run",
        init_from=m8_ckpt,
        lpips_fn=_fake_lpips,
        device=torch.device("cpu"),
    )

    # RegressBaseline 也必须原生支持 S=3。
    reg = RegressBaseline(feat_dim=12, num_patches=4, drone_res=32, dim=32, heads=4, num_layers=1, num_ctx_steps=3)
    ds = make_dataset(m9_cfg, split="val", use_cache=True)
    sample = ds[0]
    assert sample.ctx_feats is not None
    reg_out = reg(
        sample.ctx_feats.unsqueeze(0),
        sample.ctx_T_tgt.unsqueeze(0),
        sample.tgt_T.unsqueeze(0),
        sample.K_tgt.unsqueeze(0),
    )
    assert reg_out.shape == (1, 3, 32, 32)

    gen = Generator(12, 4, 32, 32, patch=8, dim=32, depth=2, heads=4, p_drop=0.0, use_prev=True, num_ctx_steps=3)
    cond = build_condition(
        sample.ctx_feats.unsqueeze(0),
        sample.ctx_T_tgt.unsqueeze(0),
        sample.K_ctx.unsqueeze(0),
        sample.tgt_T.unsqueeze(0),
        sample.K_tgt.unsqueeze(0),
        encoder_res=32,
        drone_res=32,
        tgt_patch=8,
    )
    assert cond.rays_ctx.shape == (1, 3, 4, 4, 6)
    assert gen(torch.zeros(1, 3, 32, 32), torch.ones(1), cond.ctx_feats, cond.rays_ctx, cond.rays_tgt).shape == (
        1,
        3,
        32,
        32,
    )

    monkeypatch.setattr("rvz.evaluate.metrics.make_lpips_metric", lambda _device: _fake_lpips)
    report = evaluate_checkpoint(
        m9_ckpt,
        m9_cfg,
        split="val",
        steps=2,
        max_samples=4,
        lpips_metric=_fake_lpips,
        device=torch.device("cpu"),
    )
    assert report.foreground_metrics is not None
    assert "all_foreground" in report.foreground_metrics and "dynamic_only" in report.foreground_metrics
    assert int(report.foreground_metrics["dynamic_only"]["num_samples"]) == 4

    copy_rep = evaluate_copy_nearest_cam(
        m9_cfg,
        split="val",
        max_samples=4,
        lpips_metric=_fake_lpips,
        device=torch.device("cpu"),
    )
    assert copy_rep.foreground_metrics is not None and "all_foreground" in copy_rep.foreground_metrics

    bench_rep = benchmark_latency(
        m9_cfg,
        checkpoint_path=m9_ckpt,
        steps_list=(1,),
        warmup=0,
        iters=1,
        device=torch.device("cpu"),
    )
    assert bench_rep.model_meta.get("num_ctx_steps") == 3

    # 验证 configs/linux_v2_m9.yaml 能成功解析。
    loaded = load_config("configs/linux_v2_m9.yaml")
    assert loaded.data.ctx_offsets == [-4, -1, 0]
    assert loaded.sim.randomize_scene and loaded.sim.record_fg_mask
    assert isinstance(FrozenEncoder, type)
