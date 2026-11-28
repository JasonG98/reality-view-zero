"""M6 自监督 LoRA 联合训练、CrossCamPredictor、aux_cross_cam 与端到端评估测试（离线 CPU）。"""

import ast
import json
import math
from pathlib import Path

import pytest
import torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from fakes import write_synthetic_episode
from rvz.config import Config, DataConfig, EncoderConfig, EvalConfig, ModelConfig, SimConfig, TrainConfig
from rvz.data.features import cache_features, feature_cache_dir
from rvz.evaluate.bench import benchmark_latency
from rvz.evaluate.metrics import evaluate_checkpoint_multi_steps
from rvz.evaluate.report import sample_checkpoint, sample_rollout_checkpoint
from rvz.evaluate.rollout import evaluate_rollout
from rvz.models.aux import CrossCamPredictor
from rvz.models.encoder import FrozenEncoder
from rvz.train.loop import run as run_train
from rvz.train.losses import loss_aux_cross_cam


def _make_tiny_dinov3(*, input_res: int = 32, seed: int = 0) -> FrozenEncoder:
    torch.manual_seed(seed)
    cfg = DINOv3ViTConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=input_res,
        patch_size=16,
        num_register_tokens=2,
    )
    backbone = DINOv3ViTModel(cfg)
    return FrozenEncoder(
        backbone,
        encoder_id="fake/dinov3-tiny",
        revision="m6-unit-1",
        input_res=input_res,
        patch_size=16,
        num_register_tokens=2,
        embed_dim=32,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )


def _mock_lpips(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean(dim=(1, 2, 3))


def test_aux_cross_cam_loss_gradients_and_frozen_teacher() -> None:
    """验证 CrossCamPredictor 与 loss_aux_cross_cam 仅回传学生与预测头梯度，教师严格冻结。"""
    encoder = _make_tiny_dinov3(input_res=32, seed=1)
    encoder.enable_lora(r=4, alpha=8)
    predictor = CrossCamPredictor(feat_dim=32, dim=16, depth=1, heads=4)

    rgb_t = torch.rand(2, 4, 3, 32, 32)
    student_feats_t = encoder.encode_online(rgb_t.reshape(8, 3, 32, 32), with_grad=True).view(2, 4, 4, 32)
    rays_ctx_t = torch.randn(2, 4, 4, 6)

    loss = loss_aux_cross_cam(
        predictor,
        student_feats_t,
        rays_ctx_t,
        rgb_t,
        encoder.encode_frozen,
        generator=torch.Generator().manual_seed(7),
    )
    assert loss.ndim == 0 and torch.isfinite(loss) and float(loss.item()) >= 0.0
    loss.backward()

    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in predictor.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in encoder.lora_parameters())
    frozen_with_grad = [n for n, p in encoder.named_parameters() if not p.requires_grad and p.grad is not None]
    assert not frozen_with_grad


@pytest.mark.parametrize(("variant", "aux_weight"), [("emf", 0.2), ("pmf", 0.0)])
def test_lora_stage_warmstart_resume_and_downstream_eval(tmp_path: Path, variant: str, aux_weight: float) -> None:
    """端到端离线验证 M6 lora 阶段：热启动自 meanflow、训练/resume、评估、滚动、采样与 bench。"""
    raw_dir = tmp_path / "raw"
    feats_root = tmp_path / "feats"
    write_synthetic_episode(raw_dir, seed=0, num_steps=4, num_drones=1, robot_res=32, drone_res=16)
    write_synthetic_episode(raw_dir, seed=10000, num_steps=4, num_drones=1, robot_res=32, drone_res=16)

    enc_cfg = EncoderConfig(id="fake/dinov3-tiny", res=32)
    base_encoder = _make_tiny_dinov3(input_res=32, seed=11)
    cache_features(
        raw_dir,
        feature_cache_dir(feats_root, enc_cfg),
        base_encoder,
        enc_cfg,
        batch_size=4,
        device=torch.device("cpu"),
    )

    mf_cfg = Config(
        sim=SimConfig(robot_res=32, drone_res=16, steps=4, n_drones=1),
        data=DataConfig(raw_dir=str(raw_dir), feats_dir=str(feats_root)),
        encoder=enc_cfg,
        model=ModelConfig(dim=16, depth=1, heads=4, patch=8, p_drop=0.15),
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
            meanflow_use_prev=True,
        ),
        eval=EvalConfig(steps=[1, 2], warmup=1, iters=2, rollout_steps=2),
    )
    mf_ckpt = run_train(
        mf_cfg, "meanflow", tmp_path / "runs" / "mf_init", lpips_fn=_mock_lpips, device=torch.device("cpu")
    )

    lora_cfg = Config(
        sim=mf_cfg.sim,
        data=mf_cfg.data,
        encoder=mf_cfg.encoder,
        model=mf_cfg.model,
        train=TrainConfig(
            batch=2,
            lr=1e-2,
            ema=0.9,
            seed=1,
            steps=2,
            log_every=1,
            save_every=2,
            lpips_weight=0.1,
            meanflow_variant=variant,  # type: ignore[arg-type]
            meanflow_use_prev=True,
            lr_schedule="cosine",
            warmup_steps=1,
            lora_r=4,
            lora_alpha=8,
            lora_encoder_lr=2e-3,
            lora_base_stage="meanflow",
            lora_grad_prev_frame=False,
            lora_grad_checkpointing=True,
            aux_cross_cam_weight=aux_weight,
            aux_cross_cam_dim=16,
            aux_cross_cam_depth=1,
            aux_cross_cam_heads=4,
        ),
        eval=mf_cfg.eval,
    )
    train_encoder = _make_tiny_dinov3(input_res=32, seed=11)
    frozen_before = {name: param.detach().clone() for name, param in train_encoder.named_parameters()}
    lora_run_dir = tmp_path / "runs" / f"lora_{variant}"
    lora_ckpt = run_train(
        lora_cfg,
        "lora",
        lora_run_dir,
        init_from=mf_ckpt,
        lpips_fn=_mock_lpips,
        encoder=train_encoder,
        device=torch.device("cpu"),
    )
    assert lora_ckpt.exists()
    payload = torch.load(lora_ckpt, map_location="cpu", weights_only=True)
    assert payload["stage"] == "lora"
    assert payload["lora_base_stage"] == "meanflow"
    assert payload["encoder_lora"] is not None and payload["encoder_lora_ema"] is not None
    assert payload["encoder_meta"]["lora_r"] == 4
    assert (payload["aux_predictor"] is not None) == (aux_weight > 0.0)

    # 确认主干非 LoRA 权重完全保持冻结不变。
    for name, param in train_encoder.named_parameters():
        if not param.requires_grad and name in frozen_before:
            torch.testing.assert_close(param.detach(), frozen_before[name], atol=0.0, rtol=0.0)

    # 验证 resume 正常续训 1 步。
    resume_cfg = Config(
        sim=lora_cfg.sim,
        data=lora_cfg.data,
        encoder=lora_cfg.encoder,
        model=lora_cfg.model,
        train=TrainConfig(
            batch=2,
            lr=1e-2,
            ema=0.9,
            seed=1,
            steps=3,
            log_every=1,
            save_every=3,
            lpips_weight=0.1,
            meanflow_variant=variant,  # type: ignore[arg-type]
            meanflow_use_prev=True,
            lr_schedule="cosine",
            warmup_steps=1,
            lora_r=4,
            lora_alpha=8,
            lora_encoder_lr=2e-3,
            lora_base_stage="meanflow",
            lora_grad_prev_frame=False,
            lora_grad_checkpointing=True,
            aux_cross_cam_weight=aux_weight,
            aux_cross_cam_dim=16,
            aux_cross_cam_depth=1,
            aux_cross_cam_heads=4,
        ),
        eval=lora_cfg.eval,
    )
    run_train(
        resume_cfg,
        "lora",
        lora_run_dir,
        resume=True,
        lpips_fn=_mock_lpips,
        encoder=_make_tiny_dinov3(input_res=32, seed=11),
        device=torch.device("cpu"),
    )
    log_rows = [json.loads(line) for line in (lora_run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in log_rows] == [1, 2, 3]
    assert all("encoder_lr" in row for row in log_rows)
    if aux_weight > 0.0:
        assert all("aux_loss" in row for row in log_rows)

    # 验证评估、滚动、采样与端到端 bench 全链路兼容 lora checkpoint。
    eval_reports = evaluate_checkpoint_multi_steps(
        lora_ckpt,
        lora_cfg,
        steps_list=[1, 2],
        split="val",
        out_dir=tmp_path / "runs" / f"eval_lora_{variant}",
        lpips_metric=_mock_lpips,
        encoder=_make_tiny_dinov3(input_res=32, seed=11),
        device=torch.device("cpu"),
    )
    assert [rep.sample_steps for rep in eval_reports] == [1, 2]
    assert all(rep.name == "lora" and math.isfinite(rep.lpips.mean) for rep in eval_reports)

    rollout = evaluate_rollout(
        lora_ckpt,
        lora_cfg,
        split="val",
        steps=2,
        rollout_steps=2,
        start_step=1,
        out_dir=tmp_path / "runs" / f"rollout_lora_{variant}",
        lpips_metric=_mock_lpips,
        encoder=_make_tiny_dinov3(input_res=32, seed=11),
        device=torch.device("cpu"),
    )
    assert rollout.name == "lora" and math.isfinite(rollout.drift_ratio)

    sample_out = sample_checkpoint(
        lora_ckpt,
        lora_cfg,
        seed=10000,
        step=1,
        drone_index=0,
        steps=2,
        out_dir=tmp_path / "runs" / f"sample_lora_{variant}",
        lpips_metric=_mock_lpips,
        encoder=_make_tiny_dinov3(input_res=32, seed=11),
        device=torch.device("cpu"),
    )
    assert sample_out["comparison"].exists()

    strip_out = sample_rollout_checkpoint(
        lora_ckpt,
        lora_cfg,
        seed=10000,
        start_step=1,
        drone_index=0,
        rollout_steps=2,
        steps=2,
        out_dir=tmp_path / "runs" / f"strip_lora_{variant}",
        lpips_metric=_mock_lpips,
        encoder=_make_tiny_dinov3(input_res=32, seed=11),
        device=torch.device("cpu"),
    )
    assert strip_out["strip"].exists()

    bench = benchmark_latency(
        lora_cfg,
        checkpoint_path=lora_ckpt,
        steps_list=[1, 2],
        warmup=1,
        iters=2,
        include_encoder=True,
        encoder=_make_tiny_dinov3(input_res=32, seed=11),
        out_dir=tmp_path / "runs" / f"bench_lora_{variant}",
        device=torch.device("cpu"),
    )
    assert bench.stage == "lora" and bench.encoder_stats is not None
    assert all(item.end_to_end_ms is not None for item in bench.results)


def test_models_aux_obeys_dependency_boundary() -> None:
    """ARCH §3 规则 3：rvz.models.aux 不得依赖 data / train / evaluate。"""
    path = Path(__file__).resolve().parents[1] / "src" / "rvz" / "models" / "aux.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forbidden = ("rvz.data", "rvz.train", "rvz.evaluate")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden), f"禁止导入：{alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(forbidden), f"禁止导入：{node.module}"
