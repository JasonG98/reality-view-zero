"""统一训练循环：所有阶段共用同一循环，支持 overfit、resume、EMA 与 JSONL 日志（SPEC §6.4、ARCH §5.5）。"""

import importlib.metadata
import json
import logging
import os
import platform
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from rvz.config import Config, dump_config
from rvz.data.dataset import SampleBatch, collate_samples, make_dataset
from rvz.device import autocast_ctx, get_device, seed_everything
from rvz.models.generator import Generator, build_condition
from rvz.models.regress import RegressBaseline
from rvz.train.losses import (
    LpipsFn,
    LpipsLoss,
    meanflow_loss_breakdown,
    sample_fm_inputs,
    sample_prev_condition,
    x_prediction_loss_breakdown,
)

logger = logging.getLogger(__name__)

StageName = Literal["regress", "fm", "fm_rec", "meanflow"]
_GENERATOR_STAGES = ("fm", "fm_rec", "meanflow")
TrainModel = RegressBaseline | Generator
_INIT_ARCH_KEYS = ("feat_dim", "num_ctx_patches", "encoder_res", "drone_res", "patch", "dim", "depth", "heads")
CheckpointValue = (
    None | bool | int | float | str | torch.Tensor | list["CheckpointValue"] | dict[str, "CheckpointValue"]
)


class ExponentialMovingAverage:
    """维护模型参数的指数移动平均权重（FR-TRN-3）。"""

    def __init__(self, model: nn.Module, decay: float) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay 必须在 (0, 1) 内：{decay}")
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().float().clone() for name, param in model.named_parameters()
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        # 早期按 (1 + step) / (10 + step) 预热，避免短步数训练时 EMA 长期停留在随机初始化权重。
        effective_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for name, param in model.named_parameters():
            self.shadow[name].mul_(effective_decay).add_(param.detach().float(), alpha=1.0 - effective_decay)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: tensor.detach().cpu().clone() for name, tensor in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor], device: torch.device) -> None:
        expected = set(self.shadow)
        actual = set(state)
        if actual != expected:
            raise ValueError(f"EMA 权重键不匹配：缺少 {sorted(expected - actual)}，多余 {sorted(actual - expected)}")
        for name, tensor in state.items():
            self.shadow[name] = tensor.to(device=device, dtype=torch.float32).clone()


def _git_hash() -> str | None:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else None


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "rvz": importlib.metadata.version("reality-view-zero"),
    }


def _atomic_save_checkpoint(path: Path, payload: dict[str, CheckpointValue]) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _infinite_batches(loader: DataLoader[SampleBatch]) -> Iterator[SampleBatch]:
    while True:
        yield from loader


def _build_stage_model(stage: StageName, cfg: Config, *, feat_dim: int, num_patches: int) -> TrainModel:
    if stage == "regress":
        return RegressBaseline(
            feat_dim=feat_dim,
            num_patches=num_patches,
            drone_res=cfg.sim.drone_res,
            dim=cfg.model.dim,
            heads=cfg.model.heads,
        )
    if stage in _GENERATOR_STAGES:
        use_prev = (stage == "fm_rec") or (stage == "meanflow" and cfg.train.meanflow_use_prev)
        return Generator(
            feat_dim=feat_dim,
            num_ctx_patches=num_patches,
            encoder_res=cfg.encoder.res,
            drone_res=cfg.sim.drone_res,
            patch=cfg.model.patch,
            dim=cfg.model.dim,
            depth=cfg.model.depth,
            heads=cfg.model.heads,
            p_drop=cfg.model.p_drop,
            use_prev=use_prev,
        )
    raise ValueError(f"当前里程碑仅支持 stage='regress'/'fm'/'fm_rec'/'meanflow'，收到：{stage!r}")


def _init_model_from_checkpoint(model: TrainModel, init_from: str | Path) -> None:
    """从已有 checkpoint 热启动权重（优先使用 EMA），严格校验架构一致且只允许新增 prev_* 键缺失。"""
    source_path = Path(init_from)
    if not source_path.exists():
        raise FileNotFoundError(f"init_from checkpoint 不存在：{source_path}")
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
    source_stage = str(checkpoint["stage"])
    if not isinstance(model, Generator) or source_stage not in _GENERATOR_STAGES:
        raise ValueError(f"init_from 仅支持 Generator 阶段间热启动，源 stage={source_stage!r}")
    source_meta = checkpoint["model_meta"]
    target_meta = model.model_meta()
    mismatched = [k for k in _INIT_ARCH_KEYS if source_meta.get(k) != target_meta.get(k)]
    if mismatched:
        raise ValueError(f"init_from 架构不匹配：{mismatched}")
    weights = checkpoint["ema"] if checkpoint["ema"] is not None else checkpoint["model"]
    incompatible = model.load_state_dict(weights, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"init_from 存在多余权重键：{incompatible.unexpected_keys}")
    bad_missing = [k for k in incompatible.missing_keys if not k.startswith("prev_")]
    if bad_missing:
        raise ValueError(f"init_from 缺少非递归权重键：{bad_missing}")
    logger.info(
        "从 %s（stage=%s, step=%s）热启动，新初始化递归参数 %d 个",
        source_path,
        source_stage,
        checkpoint["step"],
        len(incompatible.missing_keys),
    )


def run(
    cfg: Config,
    stage: StageName,
    run_dir: str | Path,
    *,
    resume: bool = False,
    init_from: str | Path | None = None,
    overfit_seed: int | None = None,
    lpips_fn: LpipsFn | None = None,
    device: torch.device | None = None,
) -> Path:
    """运行指定阶段训练，写入 config.yaml、log.jsonl 与 ckpt/latest.pt。"""
    if stage not in ("regress", *_GENERATOR_STAGES):
        raise ValueError(f"当前里程碑仅支持 stage='regress'/'fm'/'fm_rec'/'meanflow'，收到：{stage!r}")
    if resume and init_from is not None:
        raise ValueError("resume 与 init_from 不能同时指定")

    run_path = Path(run_dir)
    ckpt_dir = run_path / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config_yaml = dump_config(cfg)
    (run_path / "config.yaml").write_text(config_yaml, encoding="utf-8")

    seed_everything(cfg.train.seed)
    target_device = device if device is not None else get_device()

    seeds = [overfit_seed] if overfit_seed is not None else None
    dataset = make_dataset(cfg, split="train", use_cache=True, seeds=seeds)
    assert dataset.manifest is not None

    model = _build_stage_model(
        stage,
        cfg,
        feat_dim=dataset.manifest.embed_dim,
        num_patches=dataset.manifest.num_patches,
    )
    if init_from is not None:
        _init_model_from_checkpoint(model, init_from)
    model = model.to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)
    ema = ExponentialMovingAverage(model, cfg.train.ema) if cfg.train.ema > 0.0 else None

    active_lpips: LpipsFn | None = lpips_fn
    if active_lpips is None and cfg.train.lpips_weight > 0.0:
        active_lpips = LpipsLoss().to(target_device)

    start_step = 0
    latest_path = ckpt_dir / "latest.pt"
    if resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"无法 resume，缺少 checkpoint：{latest_path}")
        checkpoint = torch.load(latest_path, map_location="cpu", weights_only=True)
        if checkpoint["stage"] != stage:
            raise ValueError(f"checkpoint stage={checkpoint['stage']!r} 与当前 stage={stage!r} 不一致")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if ema is not None and checkpoint["ema"] is not None:
            ema.load_state_dict(checkpoint["ema"], target_device)
        start_step = int(checkpoint["step"])
        logger.info("从 %s 恢复训练，起始步 %d", latest_path, start_step)

    loader_gen = torch.Generator().manual_seed(cfg.train.seed + start_step)
    noise_gen = torch.Generator().manual_seed(cfg.train.seed + 100003 + start_step)
    batch_size = min(cfg.train.batch, len(dataset))
    loader: DataLoader[SampleBatch] = DataLoader(
        dataset,  # type: ignore[arg-type]  # collate_samples 将 Sample 聚合为 SampleBatch
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=cfg.train.num_workers,
        persistent_workers=cfg.train.num_workers > 0,
        collate_fn=collate_samples,
        generator=loader_gen,
    )
    batches = _infinite_batches(loader)
    log_path = run_path / "log.jsonl"
    git_hash = _git_hash()
    versions = _runtime_versions()

    model.train()
    for step in range(start_step + 1, cfg.train.steps + 1):
        step_start = time.perf_counter()
        batch = next(batches).to(target_device)
        assert batch.ctx_feats is not None

        optimizer.zero_grad(set_to_none=True)
        du_rms: float | None = None
        if stage == "regress":
            assert isinstance(model, RegressBaseline)
            with autocast_ctx(target_device):
                pred = model(batch.ctx_feats, batch.ctx_T_tgt, batch.tgt_T, batch.K_tgt)
            loss, mse_val, lpips_val = x_prediction_loss_breakdown(
                pred,
                batch.tgt_rgb,
                lpips_fn=active_lpips,
                lpips_weight=cfg.train.lpips_weight,
            )
        else:
            assert isinstance(model, Generator)
            prev_noisy: torch.Tensor | None = None
            prev_T: torch.Tensor | None = None
            prev_noise: torch.Tensor | None = None
            prev_mask: torch.Tensor | None = None
            if model.use_prev:
                prev_noisy, prev_noise, prev_mask = sample_prev_condition(
                    batch.prev_rgb,
                    noise_max=cfg.train.prev_noise_max,
                    p_drop_prev=cfg.train.p_drop_prev,
                    generator=noise_gen,
                )
                prev_T = batch.prev_T
            cond = build_condition(
                batch.ctx_feats,
                batch.ctx_T_tgt,
                batch.K_ctx,
                batch.tgt_T,
                batch.K_tgt,
                encoder_res=cfg.encoder.res,
                drone_res=cfg.sim.drone_res,
                tgt_patch=cfg.model.patch,
                prev=prev_noisy,
                prev_T=prev_T,
                prev_noise=prev_noise,
                prev_mask=prev_mask,
            )
            if stage == "meanflow":
                loss, mse_val, lpips_val, du_rms = meanflow_loss_breakdown(
                    model,
                    batch.tgt_rgb,
                    cond,
                    variant=cfg.train.meanflow_variant,
                    flow_ratio=cfg.train.meanflow_flow_ratio,
                    t_eps=cfg.train.meanflow_t_eps,
                    emf_alpha=cfg.train.meanflow_emf_alpha,
                    adaptive_p=cfg.train.meanflow_adaptive_p,
                    adaptive_c=cfg.train.meanflow_adaptive_c,
                    lpips_fn=active_lpips,
                    lpips_weight=cfg.train.lpips_weight,
                    generator=noise_gen,
                )
            else:
                x_t, t = sample_fm_inputs(batch.tgt_rgb, generator=noise_gen)
                with autocast_ctx(target_device):
                    pred = model(
                        x_t,
                        t,
                        cond.ctx_feats,
                        cond.rays_ctx,
                        cond.rays_tgt,
                        prev=cond.prev,
                        rays_prev=cond.rays_prev,
                        prev_noise=cond.prev_noise,
                        prev_mask=cond.prev_mask,
                    )
                # 损失在 autocast_ctx 外部按 fp32 计算，确保 MSE 与 VGG LPIPS 不被降回 bf16。
                loss, mse_val, lpips_val = x_prediction_loss_breakdown(
                    pred,
                    batch.tgt_rgb,
                    lpips_fn=active_lpips,
                    lpips_weight=cfg.train.lpips_weight,
                )
        assert torch.isfinite(loss), f"step {step} 出现非有限损失：{loss.item()}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if ema is not None:
            ema.update(model, step)

        step_time = time.perf_counter() - step_start
        if step == 1 or step % cfg.train.log_every == 0 or step == cfg.train.steps:
            record: dict[str, int | float | str] = {
                "step": step,
                "stage": stage,
                "loss": float(loss.detach().item()),
                "mse": mse_val,
                "lpips": lpips_val,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "step_time_s": round(step_time, 4),
            }
            if du_rms is not None:
                record["variant"] = cfg.train.meanflow_variant
                record["du_rms"] = round(du_rms, 6)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info(
                "step %d/%d loss=%.4f mse=%.4f lpips=%.4f%s (%.3fs)",
                step,
                cfg.train.steps,
                record["loss"],
                mse_val,
                lpips_val,
                f" du_rms={du_rms:.4f}" if du_rms is not None else "",
                step_time,
            )

        if step % cfg.train.save_every == 0 or step == cfg.train.steps:
            payload: dict[str, CheckpointValue] = {
                "stage": stage,
                "step": step,
                "model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                "ema": ema.state_dict() if ema is not None else None,
                "optimizer": optimizer.state_dict(),
                "model_meta": model.model_meta(),
                "meanflow_variant": cfg.train.meanflow_variant if stage == "meanflow" else None,
                "config": config_yaml,
                "git_hash": git_hash,
                "versions": versions,
            }
            _atomic_save_checkpoint(ckpt_dir / f"step_{step:07d}.pt", payload)
            _atomic_save_checkpoint(latest_path, payload)

    return latest_path
