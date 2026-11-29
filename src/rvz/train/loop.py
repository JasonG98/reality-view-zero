"""统一训练循环：所有阶段共用同一循环，支持 overfit、resume、EMA 与 JSONL 日志（SPEC §6.4、ARCH §5.5）。"""

import importlib.metadata
import json
import logging
import math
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

from rvz.config import GENERATOR_STAGES, Config, LrScheduleName, StageName, dump_config
from rvz.data.dataset import (
    EpisodeDataset,
    RolloutWindowDataset,
    SampleBatch,
    collate_rollout_windows,
    collate_samples,
    make_dataset,
)
from rvz.device import autocast_ctx, get_device, seed_everything
from rvz.models.aux import CrossCamPredictor
from rvz.models.encoder import FrozenEncoder
from rvz.models.generator import Generator, GeneratorCondition, add_prev_noise, build_condition
from rvz.models.regress import RegressBaseline
from rvz.models.sampler import sample as sample_generator
from rvz.train.losses import (
    LpipsFn,
    LpipsLoss,
    loss_aux_cross_cam,
    meanflow_loss_breakdown,
    sample_fm_inputs,
    sample_prev_condition,
    temporal_diff_loss,
    x_prediction_loss_breakdown,
)

logger = logging.getLogger(__name__)

TrainModel = RegressBaseline | Generator
_INIT_ARCH_KEYS = ("feat_dim", "num_ctx_patches", "encoder_res", "drone_res", "patch", "dim", "depth", "heads")
CheckpointValue = (
    None | bool | int | float | str | torch.Tensor | list["CheckpointValue"] | dict[str, "CheckpointValue"]
)


class ExponentialMovingAverage:
    """维护模型参数的指数移动平均权重（FR-TRN-3；trainable_only 供 M6 LoRA 复用）。"""

    def __init__(self, model: nn.Module, decay: float, *, trainable_only: bool = False) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay 必须在 (0, 1) 内：{decay}")
        self.decay = decay
        self.trainable_only = trainable_only
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().float().clone()
            for name, param in model.named_parameters()
            if not trainable_only or param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        # 早期按 (1 + step) / (10 + step) 预热，避免短步数训练时 EMA 长期停留在随机初始化权重。
        effective_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for name, param in model.named_parameters():
            if name in self.shadow:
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


def lr_multiplier(
    step_index: int,
    total_steps: int,
    *,
    schedule: LrScheduleName,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """计算 0-indexed 训练步对应的学习率倍率（支持线性预热与余弦退火）。"""
    if step_index < 0:
        raise ValueError(f"step_index 必须非负：{step_index}")
    if warmup_steps > 0 and step_index < warmup_steps:
        return (step_index + 1) / float(warmup_steps)
    if schedule == "constant":
        return 1.0
    if warmup_steps == 0:
        progress = 0.0 if total_steps <= 1 else min(1.0, step_index / float(total_steps - 1))
    else:
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, (step_index - warmup_steps + 1) / float(decay_steps))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


def p_drop_at_step(step: int, total_steps: int, start_p: float, end_p: float) -> float:
    """按 1-indexed 训练步计算相机丢弃率余弦退火值。"""
    if total_steps <= 1:
        return end_p
    progress = min(1.0, max(0.0, (step - 1) / float(total_steps - 1)))
    return end_p + 0.5 * (start_p - end_p) * (1.0 + math.cos(math.pi * progress))


def _build_lr_scheduler(optimizer: torch.optim.Optimizer, cfg: Config) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step_idx: lr_multiplier(
            step_idx,
            cfg.train.steps,
            schedule=cfg.train.lr_schedule,
            warmup_steps=cfg.train.warmup_steps,
            min_lr_ratio=cfg.train.min_lr_ratio,
        ),
    )


def _prepare_train_condition(
    batch: SampleBatch,
    cfg: Config,
    ctx_feats: torch.Tensor,
    *,
    prev_noisy: torch.Tensor | None,
    prev_T: torch.Tensor | None,
    prev_noise: torch.Tensor | None,
    prev_mask: torch.Tensor | None,
) -> GeneratorCondition:
    ctx_T_tgt = batch.ctx_T_tgt
    if cfg.train.ablation_no_time:
        ctx_feats = ctx_feats[:, -1:].expand_as(ctx_feats)
        ctx_T_tgt = ctx_T_tgt[:, -1:].expand_as(ctx_T_tgt)
    cond = build_condition(
        ctx_feats,
        ctx_T_tgt,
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
    if cfg.train.ablation_no_pose:
        cond = GeneratorCondition(
            ctx_feats=cond.ctx_feats,
            rays_ctx=torch.zeros_like(cond.rays_ctx),
            rays_tgt=torch.zeros_like(cond.rays_tgt),
            prev=cond.prev,
            rays_prev=torch.zeros_like(cond.rays_prev) if cond.rays_prev is not None else None,
            prev_noise=cond.prev_noise,
            prev_mask=cond.prev_mask,
        )
    return cond


def _rollout_self_forcing_prev(
    model: Generator,
    window_batches: list[SampleBatch],
    depth_k: int,
    cfg: Config,
    *,
    sampler_kind: Literal["fm", "meanflow"],
    noise_gen: torch.Generator,
) -> torch.Tensor:
    """在线自回归展开 `depth_k` 步，返回用于监督第 `depth_k` 步的自身预测前帧 `prev_gen`。"""
    prev_gen: torch.Tensor | None = None
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for offset in range(depth_k):
                step_batch = window_batches[offset]
                assert step_batch.ctx_feats is not None
                batch_n = step_batch.tgt_rgb.shape[0]
                if offset == 0 or prev_gen is None:
                    prev_noisy = None
                    prev_T = None
                    prev_noise = None
                else:
                    prev_noise = torch.full(
                        (batch_n,), cfg.eval.prev_noise_infer, device=step_batch.tgt_rgb.device, dtype=torch.float32
                    )
                    prev_noisy = add_prev_noise(prev_gen, prev_noise, generator=noise_gen)
                    prev_T = step_batch.prev_T
                step_cond = _prepare_train_condition(
                    step_batch,
                    cfg,
                    step_batch.ctx_feats,
                    prev_noisy=prev_noisy,
                    prev_T=prev_T,
                    prev_noise=prev_noise,
                    prev_mask=None,
                )
                prev_gen = sample_generator(
                    model,
                    step_cond,
                    steps=cfg.train.self_forcing_sample_steps,
                    kind=sampler_kind,
                    generator=noise_gen,
                )
    finally:
        if was_training:
            model.train()
    assert prev_gen is not None
    return prev_gen.detach()


def _infinite_batches(loader: DataLoader[SampleBatch]) -> Iterator[SampleBatch]:
    while True:
        yield from loader


def _infinite_windows(loader: DataLoader[list[SampleBatch]]) -> Iterator[list[SampleBatch]]:
    while True:
        yield from loader


def _build_stage_model(stage: StageName, cfg: Config, *, feat_dim: int, num_patches: int) -> TrainModel:
    num_ctx_steps = len(cfg.data.ctx_offsets)
    if stage == "regress":
        return RegressBaseline(
            feat_dim=feat_dim,
            num_patches=num_patches,
            drone_res=cfg.sim.drone_res,
            dim=cfg.model.dim,
            heads=cfg.model.heads,
            num_ctx_steps=num_ctx_steps,
        )
    if stage in GENERATOR_STAGES:
        use_prev = (
            (stage == "fm_rec")
            or (stage == "meanflow" and cfg.train.meanflow_use_prev)
            or (
                stage == "lora"
                and (
                    cfg.train.lora_base_stage == "fm_rec"
                    or (cfg.train.lora_base_stage == "meanflow" and cfg.train.meanflow_use_prev)
                )
            )
        )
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
            hourglass_shallow=cfg.model.hourglass_shallow,
            num_ctx_steps=num_ctx_steps,
        )
    raise ValueError(f"不支持的训练阶段：{stage!r}")


def _init_model_from_checkpoint(
    model: TrainModel,
    init_from: str | Path,
    *,
    encoder: FrozenEncoder | None = None,
) -> None:
    """从已有 checkpoint 热启动权重（优先使用 EMA），严格校验架构一致且只允许新增 prev_* 键缺失或 2->S 扩展。"""
    source_path = Path(init_from)
    if not source_path.exists():
        raise FileNotFoundError(f"init_from checkpoint 不存在：{source_path}")
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
    source_stage = str(checkpoint["stage"])
    if not isinstance(model, Generator) or source_stage not in GENERATOR_STAGES:
        raise ValueError(f"init_from 仅支持 Generator 阶段间热启动，源 stage={source_stage!r}")
    source_meta = checkpoint["model_meta"]
    target_meta = model.model_meta()
    mismatched = [k for k in _INIT_ARCH_KEYS if source_meta.get(k) != target_meta.get(k)]
    if source_meta.get("hourglass_shallow", 0) != target_meta.get("hourglass_shallow", 0):
        mismatched.append("hourglass_shallow")
    if mismatched:
        raise ValueError(f"init_from 架构不匹配：{mismatched}")
    raw_weights = checkpoint["ema"] if checkpoint["ema"] is not None else checkpoint["model"]
    weights = dict(raw_weights)
    src_ctx_steps = int(source_meta.get("num_ctx_steps", 2))
    tgt_ctx_steps = int(target_meta.get("num_ctx_steps", 2))
    if src_ctx_steps != tgt_ctx_steps:
        if tgt_ctx_steps < src_ctx_steps:
            raise ValueError(f"init_from 不支持缩减历史上下文步数：{src_ctx_steps} -> {tgt_ctx_steps}")
        src_time_embed = weights["ctx_time_embed"]
        # M8(2 步) -> M9(S 步) 热启动：将历史槽位复制为原 prev 嵌入，保持末位 curr 嵌入不变。
        weights["ctx_time_embed"] = torch.cat(
            [src_time_embed[:, :1].expand(-1, tgt_ctx_steps - 1, -1, -1, -1), src_time_embed[:, -1:]],
            dim=1,
        ).clone()
    incompatible = model.load_state_dict(weights, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"init_from 存在多余权重键：{incompatible.unexpected_keys}")
    bad_missing = [k for k in incompatible.missing_keys if not k.startswith("prev_")]
    if bad_missing:
        raise ValueError(f"init_from 缺少非递归权重键：{bad_missing}")
    if encoder is not None and source_stage == "lora":
        lora_weights = checkpoint.get("encoder_lora_ema") or checkpoint.get("encoder_lora")
        if lora_weights is not None:
            encoder.load_lora_state_dict(lora_weights)
    logger.info(
        "从 %s（stage=%s, step=%s, ctx_steps %d->%d）热启动，新初始化递归参数 %d 个",
        source_path,
        source_stage,
        checkpoint["step"],
        src_ctx_steps,
        tgt_ctx_steps,
        len(incompatible.missing_keys),
    )


def _encode_lora_batch(
    encoder: FrozenEncoder,
    ctx_rgb: torch.Tensor,
    *,
    grad_prev_frame: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在线编码 `(B, S, 4, 3, H, W)` 为 `(B, S, 4, N, C)`，并单独返回当前步特征 `(B, 4, N, C)`。"""
    batch, num_steps, num_cams, channels, height, width = ctx_rgb.shape
    assert num_steps >= 2 and num_cams == 4 and channels == 3
    if num_steps > 2 and not grad_prev_frame:
        hist_flat = ctx_rgb[:, :-1].reshape(batch * (num_steps - 1) * num_cams, channels, height, width)
        feats_hist = encoder.encode_online(hist_flat, with_grad=False).view(
            batch, num_steps - 1, num_cams, encoder.num_patches, encoder.embed_dim
        )
    else:
        hist_slices = [
            encoder.encode_online(
                ctx_rgb[:, idx].reshape(batch * num_cams, channels, height, width),
                with_grad=grad_prev_frame,
            ).view(batch, num_cams, encoder.num_patches, encoder.embed_dim)
            for idx in range(num_steps - 1)
        ]
        feats_hist = torch.stack(hist_slices, dim=1)
    curr_flat = ctx_rgb[:, -1].reshape(batch * num_cams, channels, height, width)
    feats_curr = encoder.encode_online(curr_flat, with_grad=True).view(
        batch, num_cams, encoder.num_patches, encoder.embed_dim
    )
    return torch.cat([feats_hist, feats_curr.unsqueeze(1)], dim=1), feats_curr


def run(
    cfg: Config,
    stage: StageName,
    run_dir: str | Path,
    *,
    resume: bool = False,
    init_from: str | Path | None = None,
    overfit_seed: int | None = None,
    lpips_fn: LpipsFn | None = None,
    encoder: FrozenEncoder | None = None,
    device: torch.device | None = None,
) -> Path:
    """运行指定阶段训练，写入 config.yaml、log.jsonl 与 ckpt/latest.pt。"""
    if stage not in ("regress", *GENERATOR_STAGES):
        raise ValueError(f"不支持的训练阶段：{stage!r}")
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
    active_encoder: FrozenEncoder | None = None
    aux_predictor: CrossCamPredictor | None = None
    if stage == "lora":
        dataset = make_dataset(cfg, split="train", use_cache=False, seeds=seeds, load_fg_mask=False)
        active_encoder = encoder if encoder is not None else FrozenEncoder.from_config(cfg.encoder)
        if not active_encoder.lora_enabled:
            active_encoder.enable_lora(cfg.train.lora_r, cfg.train.lora_alpha)
        if cfg.train.lora_grad_checkpointing:
            active_encoder.enable_gradient_checkpointing()
        active_encoder = active_encoder.to(target_device)
        feat_dim = active_encoder.embed_dim
        num_patches = active_encoder.num_patches
    else:
        dataset = make_dataset(cfg, split="train", use_cache=True, seeds=seeds, load_fg_mask=False)
        assert dataset.manifest is not None
        feat_dim = dataset.manifest.embed_dim
        num_patches = dataset.manifest.num_patches

    model = _build_stage_model(stage, cfg, feat_dim=feat_dim, num_patches=num_patches)
    if init_from is not None:
        _init_model_from_checkpoint(model, init_from, encoder=active_encoder)
    model = model.to(target_device)

    if stage == "lora" and cfg.train.aux_cross_cam_weight > 0.0:
        aux_predictor = CrossCamPredictor(
            feat_dim,
            dim=cfg.train.aux_cross_cam_dim,
            depth=cfg.train.aux_cross_cam_depth,
            heads=cfg.train.aux_cross_cam_heads,
        ).to(target_device)

    if stage == "lora":
        assert active_encoder is not None
        gen_and_aux_params = list(model.parameters()) + (
            list(aux_predictor.parameters()) if aux_predictor is not None else []
        )
        lora_params = active_encoder.lora_parameters()
        optimizer = torch.optim.AdamW(
            [
                {"params": gen_and_aux_params, "lr": cfg.train.lr},
                {"params": lora_params, "lr": cfg.train.lora_encoder_lr},
            ]
        )
        clip_params: list[nn.Parameter] = gen_and_aux_params + lora_params
    else:
        clip_params = list(model.parameters())
        optimizer = torch.optim.AdamW(clip_params, lr=cfg.train.lr)

    scheduler = _build_lr_scheduler(optimizer, cfg)
    ema = ExponentialMovingAverage(model, cfg.train.ema) if cfg.train.ema > 0.0 else None
    encoder_ema = (
        ExponentialMovingAverage(active_encoder, cfg.train.ema, trainable_only=True)
        if (active_encoder is not None and cfg.train.ema > 0.0)
        else None
    )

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
        if active_encoder is not None:
            lora_state = checkpoint.get("encoder_lora")
            if lora_state is None:
                raise ValueError("lora checkpoint 缺少 encoder_lora 权重")
            active_encoder.load_lora_state_dict(lora_state)
        if aux_predictor is not None and checkpoint.get("aux_predictor") is not None:
            aux_predictor.load_state_dict(checkpoint["aux_predictor"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        sched_state = checkpoint.get("scheduler")
        if sched_state is not None:
            scheduler.load_state_dict(sched_state)
        scheduler.last_epoch = start_step
        for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs, strict=True):
            group["lr"] = base_lr * lr_multiplier(
                start_step,
                cfg.train.steps,
                schedule=cfg.train.lr_schedule,
                warmup_steps=cfg.train.warmup_steps,
                min_lr_ratio=cfg.train.min_lr_ratio,
            )
        if ema is not None and checkpoint["ema"] is not None:
            ema.load_state_dict(checkpoint["ema"], target_device)
        if encoder_ema is not None and checkpoint.get("encoder_lora_ema") is not None:
            encoder_ema.load_state_dict(checkpoint["encoder_lora_ema"], target_device)
        logger.info("从 %s 恢复训练，起始步 %d", latest_path, start_step)

    loader_gen = torch.Generator().manual_seed(cfg.train.seed + start_step)
    noise_gen = torch.Generator().manual_seed(cfg.train.seed + 100003 + start_step)
    use_self_forcing = (
        stage in ("fm_rec", "meanflow")
        and cfg.train.self_forcing_prob > 0.0
        and isinstance(model, Generator)
        and model.use_prev
    )
    if stage == "lora" and cfg.train.self_forcing_prob > 0.0:
        raise ValueError("M10 Self-Forcing 仅支持 fm_rec / meanflow 阶段（不支持 lora 在线编码窗口）")
    if use_self_forcing:
        assert isinstance(dataset, EpisodeDataset)
        window_ds = RolloutWindowDataset(dataset, window_len=cfg.train.self_forcing_rollout_len)
        batch_size = min(cfg.train.batch, len(window_ds))
        window_loader: DataLoader[list[SampleBatch]] = DataLoader(
            window_ds,  # type: ignore[arg-type]
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=cfg.train.num_workers,
            persistent_workers=cfg.train.num_workers > 0,
            collate_fn=collate_rollout_windows,
            generator=loader_gen,
        )
        batches: Iterator[SampleBatch] | None = None
        window_iter: Iterator[list[SampleBatch]] | None = _infinite_windows(window_loader)
    else:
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
        window_iter = None
    log_path = run_path / "log.jsonl"
    git_hash = _git_hash()
    versions = _runtime_versions()

    model.train()
    if aux_predictor is not None:
        aux_predictor.train()
    use_meanflow_loss = stage == "meanflow" or (stage == "lora" and cfg.train.lora_base_stage == "meanflow")
    grad_accum = cfg.train.grad_accum_steps
    base_p_drop = cfg.model.p_drop
    for step in range(start_step + 1, cfg.train.steps + 1):
        step_start = time.perf_counter()
        if cfg.train.p_drop_end is not None and isinstance(model, Generator):
            model.p_drop = p_drop_at_step(step, cfg.train.steps, base_p_drop, cfg.train.p_drop_end)

        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        mse_sum = 0.0
        lpips_sum = 0.0
        du_rms_sum = 0.0
        du_rms_count = 0
        aux_sum = 0.0
        aux_count = 0

        for _micro in range(grad_accum):
            prev_pred_clean: torch.Tensor | None = None
            prev_gt_clean: torch.Tensor | None = None
            prev_source_rgb: torch.Tensor | None = None
            if use_self_forcing:
                assert window_iter is not None and isinstance(model, Generator)
                raw_window = next(window_iter)
                if float(torch.rand(1, generator=noise_gen).item()) < cfg.train.self_forcing_prob:
                    depth_k = int(torch.randint(1, len(raw_window), (1,), generator=noise_gen).item())
                    # 只搬运 rollout 实际消费的 0..depth_k 帧，避免整窗 L 帧全部上显存。
                    window_batches = [wb.to(target_device) for wb in raw_window[: depth_k + 1]]
                    prev_gen = _rollout_self_forcing_prev(
                        model,
                        window_batches,
                        depth_k,
                        cfg,
                        sampler_kind=("meanflow" if use_meanflow_loss else "fm"),
                        noise_gen=noise_gen,
                    )
                    batch = window_batches[depth_k]
                    prev_source_rgb = prev_gen
                    prev_pred_clean = prev_gen
                    prev_gt_clean = batch.prev_rgb
                else:
                    batch = raw_window[-1].to(target_device)
                    prev_source_rgb = batch.prev_rgb
            else:
                assert batches is not None
                batch = next(batches).to(target_device)

            du_rms: float | None = None
            aux_val: float | None = None
            if stage == "regress":
                assert isinstance(model, RegressBaseline) and batch.ctx_feats is not None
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
                feats_curr: torch.Tensor | None = None
                if stage == "lora":
                    assert active_encoder is not None and batch.ctx_rgb is not None
                    ctx_feats, feats_curr = _encode_lora_batch(
                        active_encoder,
                        batch.ctx_rgb,
                        grad_prev_frame=cfg.train.lora_grad_prev_frame,
                    )
                else:
                    assert batch.ctx_feats is not None
                    ctx_feats = batch.ctx_feats

                prev_noisy: torch.Tensor | None = None
                prev_T: torch.Tensor | None = None
                prev_noise: torch.Tensor | None = None
                prev_mask: torch.Tensor | None = None
                if model.use_prev:
                    prev_input = prev_source_rgb if prev_source_rgb is not None else batch.prev_rgb
                    prev_noisy, prev_noise, prev_mask = sample_prev_condition(
                        prev_input,
                        noise_max=cfg.train.prev_noise_max,
                        p_drop_prev=cfg.train.p_drop_prev,
                        generator=noise_gen,
                    )
                    prev_T = batch.prev_T
                cond = _prepare_train_condition(
                    batch,
                    cfg,
                    ctx_feats,
                    prev_noisy=prev_noisy,
                    prev_T=prev_T,
                    prev_noise=prev_noise,
                    prev_mask=prev_mask,
                )
                if use_meanflow_loss:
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
                        prev_pred_clean=prev_pred_clean,
                        prev_gt_clean=prev_gt_clean,
                        temporal_diff_weight=cfg.train.temporal_diff_weight,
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
                    if (
                        cfg.train.temporal_diff_weight > 0.0
                        and prev_pred_clean is not None
                        and prev_gt_clean is not None
                    ):
                        diff_loss = temporal_diff_loss(
                            pred, batch.tgt_rgb, prev_pred_clean, prev_gt_clean, cond.prev_mask
                        )
                        loss = loss + cfg.train.temporal_diff_weight * diff_loss
                if aux_predictor is not None:
                    assert active_encoder is not None and feats_curr is not None and batch.ctx_rgb is not None
                    aux_loss = loss_aux_cross_cam(
                        aux_predictor,
                        feats_curr,
                        cond.rays_ctx[:, -1],
                        batch.ctx_rgb[:, -1],
                        active_encoder.encode_frozen,
                        generator=noise_gen,
                    )
                    aux_val = float(aux_loss.detach().item())
                    loss = loss + cfg.train.aux_cross_cam_weight * aux_loss

            assert torch.isfinite(loss), f"step {step} 出现非有限损失：{loss.item()}"
            loss_sum += float(loss.detach().item())
            mse_sum += mse_val
            lpips_sum += lpips_val
            if du_rms is not None:
                du_rms_sum += du_rms
                du_rms_count += 1
            if aux_val is not None:
                aux_sum += aux_val
                aux_count += 1
            (loss / grad_accum if grad_accum > 1 else loss).backward()

        step_lr = float(optimizer.param_groups[0]["lr"])
        encoder_lr = float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups) > 1 else None
        torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(model, step)
        if encoder_ema is not None and active_encoder is not None:
            encoder_ema.update(active_encoder, step)

        step_time = time.perf_counter() - step_start
        if step == 1 or step % cfg.train.log_every == 0 or step == cfg.train.steps:
            avg_loss = loss_sum / grad_accum
            avg_mse = mse_sum / grad_accum
            avg_lpips = lpips_sum / grad_accum
            avg_du_rms = (du_rms_sum / du_rms_count) if du_rms_count > 0 else None
            avg_aux = (aux_sum / aux_count) if aux_count > 0 else None
            record: dict[str, int | float | str] = {
                "step": step,
                "stage": stage,
                "loss": round(avg_loss, 6),
                "mse": avg_mse,
                "lpips": avg_lpips,
                "lr": step_lr,
                "step_time_s": round(step_time, 4),
            }
            if cfg.train.p_drop_end is not None and isinstance(model, Generator):
                record["p_drop"] = round(model.p_drop, 4)
            if avg_du_rms is not None:
                record["variant"] = cfg.train.meanflow_variant
                record["du_rms"] = round(avg_du_rms, 6)
            if avg_aux is not None:
                record["aux_loss"] = round(avg_aux, 6)
            if encoder_lr is not None:
                record["encoder_lr"] = encoder_lr
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info(
                "step %d/%d loss=%.4f mse=%.4f lpips=%.4f%s%s (%.3fs)",
                step,
                cfg.train.steps,
                avg_loss,
                avg_mse,
                avg_lpips,
                f" du_rms={avg_du_rms:.4f}" if avg_du_rms is not None else "",
                f" aux={avg_aux:.4f}" if avg_aux is not None else "",
                step_time,
            )

        if step % cfg.train.save_every == 0 or step == cfg.train.steps:
            payload: dict[str, CheckpointValue] = {
                "stage": stage,
                "step": step,
                "model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                "ema": ema.state_dict() if ema is not None else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "model_meta": model.model_meta(),
                "meanflow_variant": cfg.train.meanflow_variant if use_meanflow_loss else None,
                "lora_base_stage": cfg.train.lora_base_stage if stage == "lora" else None,
                "encoder_meta": active_encoder.encoder_meta() if active_encoder is not None else None,
                "encoder_lora": active_encoder.lora_state_dict() if active_encoder is not None else None,
                "encoder_lora_ema": encoder_ema.state_dict() if encoder_ema is not None else None,
                "aux_predictor": (
                    {name: tensor.detach().cpu() for name, tensor in aux_predictor.state_dict().items()}
                    if aux_predictor is not None
                    else None
                ),
                "config": config_yaml,
                "git_hash": git_hash,
                "versions": versions,
            }
            _atomic_save_checkpoint(ckpt_dir / f"step_{step:07d}.pt", payload)
            _atomic_save_checkpoint(latest_path, payload)

    return latest_path
