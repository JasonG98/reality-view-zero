"""M5 MeanFlow（pmf/emf）、少步采样器与 bench 基准测试单元与回归测试。"""

import json
import math
import sys
from pathlib import Path

import pytest
import torch

from fakes import DeterministicFakeEncoder, write_synthetic_episode
from rvz.config import Config, DataConfig, EncoderConfig, EvalConfig, ModelConfig, SimConfig, TrainConfig
from rvz.data.features import cache_features, feature_cache_dir
from rvz.evaluate.bench import benchmark_latency, measure_latency
from rvz.geometry import intrinsics_from_fovy
from rvz.models.generator import Generator, GeneratorCondition, build_condition
from rvz.models.sampler import sample
from rvz.train.loop import lr_multiplier
from rvz.train.loop import run as run_train
from rvz.train.losses import (
    _estimate_du_dt_pmf,
    _estimate_x_target_emf,
    loss_meanflow,
    meanflow_loss_breakdown,
    sample_meanflow_times,
)


def _make_tiny_generator(*, use_prev: bool = False, p_drop: float = 0.0, seed: int = 0) -> Generator:
    model = Generator(
        feat_dim=12,
        num_ctx_patches=4,
        encoder_res=32,
        drone_res=16,
        patch=8,
        dim=16,
        depth=2,
        heads=4,
        p_drop=p_drop,
        use_prev=use_prev,
    )
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "adaLN_modulation" in name or "final_layer.linear" in name or "dt_mlp" in name:
                param.copy_(torch.randn(param.shape, generator=gen) * 0.1)
    return model


def _make_tiny_batch(batch: int = 4, *, with_prev: bool = False) -> tuple[torch.Tensor, GeneratorCondition]:
    gen = torch.Generator().manual_seed(42)
    x1 = torch.rand(batch, 3, 16, 16, generator=gen) * 2.0 - 1.0
    ctx_feats = torch.randn(batch, 2, 4, 4, 12, generator=gen)
    ctx_T_tgt = torch.eye(4, dtype=torch.float32).view(1, 1, 1, 4, 4).expand(batch, 2, 4, 4, 4).clone()
    ctx_T_tgt[:, :, :, :3, 3] = torch.randn(batch, 2, 4, 3, generator=gen) * 0.2
    K_cam = torch.from_numpy(intrinsics_from_fovy(90.0, 32, 32))
    K_ctx = K_cam.view(1, 1, 3, 3).expand(batch, 4, 3, 3).clone()
    tgt_T = torch.eye(4, dtype=torch.float32).view(1, 4, 4).expand(batch, 4, 4).clone()
    tgt_T[:, 0, 3] = -1.5
    tgt_T[:, 2, 3] = 0.8
    K_tgt = torch.from_numpy(intrinsics_from_fovy(90.0, 16, 16)).view(1, 3, 3).expand(batch, 3, 3).clone()

    prev = torch.randn(batch, 3, 16, 16, generator=gen) if with_prev else None
    prev_T = tgt_T.clone() if with_prev else None
    prev_noise = torch.linspace(0.1, 0.6, batch) if with_prev else None
    prev_mask = torch.tensor([idx % 2 == 0 for idx in range(batch)], dtype=torch.bool) if with_prev else None
    cond = build_condition(
        ctx_feats,
        ctx_T_tgt,
        K_ctx,
        tgt_T,
        K_tgt,
        encoder_res=32,
        drone_res=16,
        tgt_patch=8,
        prev=prev,
        prev_T=prev_T,
        prev_noise=prev_noise,
        prev_mask=prev_mask,
    )
    return x1, cond


def test_sample_meanflow_times_bounds_and_flow_ratio() -> None:
    t, r = sample_meanflow_times(
        2048,
        torch.device("cpu"),
        flow_ratio=0.5,
        t_eps=0.05,
        generator=torch.Generator().manual_seed(0),
    )
    assert t.shape == (2048,) and r.shape == (2048,)
    assert float(t.min().item()) >= 0.0
    assert float(t.max().item()) <= 0.95 + 1e-6
    assert float(r.max().item()) <= 1.0 + 1e-6
    assert bool((r >= t).all().item())
    diag_ratio = float((r == t).float().mean().item())
    assert 0.42 < diag_ratio < 0.58

    t_off, r_off = sample_meanflow_times(
        256,
        torch.device("cpu"),
        flow_ratio=0.0,
        t_eps=0.05,
        generator=torch.Generator().manual_seed(1),
    )
    assert bool((r_off >= t_off).all().item())
    assert float((r_off > t_off).float().mean().item()) > 0.99


def test_pmf_jvp_matches_central_difference_and_semigroup_emf_limit() -> None:
    """回归：pMF JVP 在含 cam_mask 与混合 prev_mask 时精确匹配中心差分；EMF 半群小步长极限与 JVP 一致。"""
    model = _make_tiny_generator(use_prev=True, p_drop=0.5, seed=7)
    model.train()
    x1, cond = _make_tiny_batch(batch=2, with_prev=True)
    gen = torch.Generator().manual_seed(9)
    noise = torch.randn(x1.shape, generator=gen)
    t = torch.tensor([0.2, 0.55], dtype=torch.float32)
    r = torch.tensor([0.85, 0.95], dtype=torch.float32)
    t_v = t.view(-1, 1, 1, 1)
    x_t = (1.0 - t_v) * noise + t_v * x1
    v_c = x1 - noise
    cam_mask = model.sample_camera_mask(2, x_t.device, gen)
    assert cam_mask is not None

    du_jvp = _estimate_du_dt_pmf(model, x_t, t, r, v_c, cond, cam_mask)
    assert du_jvp.shape == x_t.shape and torch.isfinite(du_jvp).all()

    def _eval_u(x_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x_hat = model(
                x_in,
                t_in,
                cond.ctx_feats,
                cond.rays_ctx,
                cond.rays_tgt,
                r=r,
                prev=cond.prev,
                rays_prev=cond.rays_prev,
                prev_noise=cond.prev_noise,
                prev_mask=cond.prev_mask,
                cam_mask=cam_mask,
                use_math_attn=True,
            )
            return (x_hat - x_in) / (1.0 - t_in).view(-1, 1, 1, 1)

    eps = 5e-5
    du_numeric = (_eval_u(x_t + eps * v_c, t + eps) - _eval_u(x_t - eps * v_c, t - eps)) / (2.0 * eps)
    cos_num = float(torch.nn.functional.cosine_similarity(du_jvp.flatten(), du_numeric.flatten(), dim=0).item())
    assert cos_num > 0.99999
    rel_l2 = float((du_jvp - du_numeric).norm().item() / max(du_jvp.norm().item(), 1e-8))
    assert rel_l2 < 2e-3

    # 验证半群 EMF 在默认 alpha=0.5 下输出有限有界，且在 alpha -> 0+ 极限下等价于 MeanFlow 微分恒等式：
    # (u_tgt - u_0) / alpha -> (v_c - u_0) + (r - t) * du_jvp。
    x_tgt_mid, du_rms_mid = _estimate_x_target_emf(model, x1, noise, t, r, v_c, cond, cam_mask, emf_alpha=0.5)
    assert x_tgt_mid.shape == x1.shape and torch.isfinite(x_tgt_mid).all() and math.isfinite(du_rms_mid)

    alpha_small = 1e-4
    x_tgt_small, _ = _estimate_x_target_emf(model, x1, noise, t, r, v_c, cond, cam_mask, emf_alpha=alpha_small)
    u0 = _eval_u(x_t, t)
    u_tgt_small = (x_tgt_small - x_t) / (1.0 - t_v)
    lhs = (u_tgt_small - u0) / alpha_small
    rhs = (v_c - u0) + (r - t).view(-1, 1, 1, 1) * du_jvp
    cos_limit = float(torch.nn.functional.cosine_similarity(lhs.flatten(), rhs.flatten(), dim=0).item())
    assert cos_limit > 0.999


@pytest.mark.parametrize("variant", ["pmf", "emf"])
@pytest.mark.parametrize("use_prev", [False, True])
def test_meanflow_loss_gradients_cover_dt_mlp_and_optional_prev(variant: str, use_prev: bool) -> None:
    model = _make_tiny_generator(use_prev=use_prev, p_drop=0.2, seed=3)
    model.train()
    x1, cond = _make_tiny_batch(batch=4, with_prev=use_prev)

    def _mock_lpips(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (pred - target).abs().mean(dim=(1, 2, 3))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for step in range(2):
        optimizer.zero_grad()
        loss, mse_val, lpips_val, du_rms = meanflow_loss_breakdown(
            model,
            x1,
            cond,
            variant=variant,  # type: ignore[arg-type]
            flow_ratio=0.25,
            t_eps=0.05,
            emf_alpha=0.5,
            adaptive_p=1.0,
            adaptive_c=0.05,
            lpips_fn=_mock_lpips,
            lpips_weight=0.2,
            generator=torch.Generator().manual_seed(100 + step),
        )
        assert torch.isfinite(loss)
        assert math.isfinite(mse_val) and math.isfinite(lpips_val) and math.isfinite(du_rms)
        assert du_rms > 0.0
        loss.backward()
        optimizer.step()

    dt_params = [(n, p) for n, p in model.named_parameters() if "dt_mlp" in n]
    assert len(dt_params) > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in dt_params)
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for _, p in dt_params)

    if use_prev:
        prev_params = [(n, p) for n, p in model.named_parameters() if n.startswith("prev_")]
        assert len(prev_params) > 0
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0
            for _, p in prev_params
        )

    # 公开简化入口 loss_meanflow 返回标量张量。
    scalar_loss = loss_meanflow(
        model,
        x1,
        cond,
        variant=variant,  # type: ignore[arg-type]
        generator=torch.Generator().manual_seed(55),
    )
    assert scalar_loss.ndim == 0 and torch.isfinite(scalar_loss)


@pytest.mark.parametrize("steps", [1, 2, 4])
def test_meanflow_sampler_exact_for_curved_quadratic_trajectory(steps: int) -> None:
    """回归：非线性二次弯曲流上，给定精确平均速度对应的 x-prediction Oracle，MeanFlow 1/2/4 步均精确命中终点。"""
    _, cond = _make_tiny_batch(batch=2, with_prev=False)
    gen_x1 = torch.Generator().manual_seed(2026)
    target_x1 = torch.rand(2, 3, 16, 16, generator=gen_x1) * 1.4 - 0.7
    delta = torch.randn(2, 3, 16, 16, generator=gen_x1) * 0.4

    # 采样器将从此 seed 采出初始噪声 x0，解析构造轨迹 x(τ) = (1-τ)x0 + τx1 + τ(1-τ)δ。
    x0 = torch.randn(2, 3, 16, 16, generator=torch.Generator().manual_seed(19))

    class _CurvedMeanFlowOracle:
        drone_res = 16

        def __call__(
            self,
            x_t: torch.Tensor,
            t: torch.Tensor,
            *args: object,
            r: torch.Tensor | None = None,
            **kwargs: object,
        ) -> torch.Tensor:
            assert r is not None
            t_v = t.view(-1, 1, 1, 1)
            r_v = r.view(-1, 1, 1, 1)
            u_exact = (target_x1 - x0) + (1.0 - t_v - r_v) * delta
            return x_t + (1.0 - t_v) * u_exact

    out = sample(
        _CurvedMeanFlowOracle(),  # type: ignore[arg-type]
        cond,
        steps=steps,
        kind="meanflow",
        generator=torch.Generator().manual_seed(19),
    )
    torch.testing.assert_close(out, target_x1, atol=1e-5, rtol=0.0)


def test_measure_latency_and_benchmark_latency_cpu(tmp_path: Path) -> None:
    model = _make_tiny_generator(use_prev=False, seed=0).eval()
    _, cond = _make_tiny_batch(batch=1, with_prev=False)
    stats = measure_latency(model, cond, steps=2, device=torch.device("cpu"), kind="meanflow", warmup=1, iters=3)
    assert stats.steps == 2 and stats.kind == "meanflow" and stats.batch_size == 1
    assert stats.mean_ms > 0.0 and stats.fps > 0.0 and math.isfinite(stats.std_ms)
    assert stats.peak_memory_mb is None

    cfg = Config(
        sim=SimConfig(robot_res=32, drone_res=16, steps=4, n_drones=1),
        encoder=EncoderConfig(id="fake/dinov3-tiny", res=32),
        model=ModelConfig(dim=16, depth=1, heads=4, patch=8),
        train=TrainConfig(batch=2, steps=2, log_every=1, save_every=2),
        eval=EvalConfig(steps=[1, 2], warmup=1, iters=2),
    )
    bench_dir = tmp_path / "bench"
    report = benchmark_latency(cfg, out_dir=bench_dir, device=torch.device("cpu"))
    assert report.batch_size == 1 and report.warmup == 1 and report.iters == 2
    assert [item.steps for item in report.results] == [1, 2]
    assert report.params > 0
    out_file = bench_dir / f"bench_{sys.platform}.json"
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(loaded["results"]) == 2
    assert loaded["encoder_stats"] is None

    fake_encoder = DeterministicFakeEncoder(encoder_id=cfg.encoder.id, input_res=cfg.encoder.res)
    e2e_report = benchmark_latency(
        cfg,
        include_encoder=True,
        encoder=fake_encoder,
        out_dir=tmp_path / "bench_e2e",
        device=torch.device("cpu"),
    )
    assert e2e_report.encoder_stats is not None
    assert e2e_report.encoder_stats.num_cams == 4 and e2e_report.encoder_stats.mean_ms > 0.0
    for item in e2e_report.results:
        assert item.end_to_end_ms is not None and item.end_to_end_fps is not None
        assert item.end_to_end_ms >= item.mean_ms


def test_lr_schedule_cosine_warmup_and_resume(tmp_path: Path) -> None:
    """验证 warmup + cosine LR 倍率曲线及 train/resume 恢复一致性。"""
    assert lr_multiplier(0, 10, schedule="constant", warmup_steps=0, min_lr_ratio=0.1) == pytest.approx(1.0)
    assert lr_multiplier(0, 10, schedule="cosine", warmup_steps=2, min_lr_ratio=0.1) == pytest.approx(0.5)
    assert lr_multiplier(1, 10, schedule="cosine", warmup_steps=2, min_lr_ratio=0.1) == pytest.approx(1.0)
    mid = lr_multiplier(5, 10, schedule="cosine", warmup_steps=2, min_lr_ratio=0.1)
    assert 0.1 < mid < 1.0
    assert lr_multiplier(9, 10, schedule="cosine", warmup_steps=2, min_lr_ratio=0.1) == pytest.approx(0.1)

    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    write_synthetic_episode(raw_dir, seed=0, num_steps=4, num_drones=1, robot_res=32, drone_res=16)
    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32)
    cache_features(
        raw_dir,
        feature_cache_dir(feats_root, enc_cfg),
        DeterministicFakeEncoder(encoder_id=enc_cfg.id, input_res=enc_cfg.res),
        enc_cfg,
        batch_size=4,
        device=torch.device("cpu"),
    )
    run_dir = tmp_path / "run_cos"
    base_cfg = Config(
        sim=SimConfig(robot_res=32, drone_res=16, steps=4, n_drones=1),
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
            lr_schedule="cosine",
            warmup_steps=1,
            min_lr_ratio=0.1,
        ),
    )
    run_dir_full = tmp_path / "run_cos_full"
    full_cfg = Config(
        sim=base_cfg.sim,
        data=base_cfg.data,
        encoder=base_cfg.encoder,
        model=base_cfg.model,
        train=TrainConfig(
            batch=2,
            lr=1e-2,
            ema=0.9,
            steps=4,
            log_every=1,
            save_every=4,
            lpips_weight=0.0,
            lr_schedule="cosine",
            warmup_steps=1,
            min_lr_ratio=0.1,
        ),
    )
    run_train(full_cfg, "fm", run_dir_full, device=torch.device("cpu"))
    full_lrs = [
        json.loads(line)["lr"] for line in (run_dir_full / "log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(full_lrs) == 4
    assert full_lrs[0] == pytest.approx(1e-2)
    assert full_lrs[0] > full_lrs[1] > full_lrs[2] > full_lrs[3]
    assert full_lrs[3] == pytest.approx(1e-3, rel=1e-4)

    run_train(base_cfg, "fm", run_dir, device=torch.device("cpu"))
    run_train(full_cfg, "fm", run_dir, resume=True, device=torch.device("cpu"))
    rows = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    lrs = [row["lr"] for row in rows]
    assert len(lrs) == 4
    # 恢复后 step 3/4 按目标总步数 4 精确对齐完整曲线。
    assert lrs[2:] == pytest.approx(full_lrs[2:], rel=1e-5)
