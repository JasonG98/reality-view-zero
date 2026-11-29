"""评估指标（LPIPS/PSNR/SSIM）、基线、消融与 checkpoint 评估（SPEC §7.1–7.3、ARCH §5.6）。"""

import importlib.metadata
import json
import math
import platform
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import lpips
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rvz.config import Config, EncoderConfig
from rvz.data.dataset import EpisodeDataset, Sample, SampleBatch, SplitName, collate_samples, make_dataset
from rvz.device import autocast_ctx, get_device
from rvz.evaluate.buckets import BucketStats, MetricSummary, SampleBucketMeta, aggregate_buckets, summarize_values
from rvz.models.encoder import FrozenEncoder
from rvz.models.generator import Generator, GeneratorCondition, build_condition
from rvz.models.regress import RegressBaseline
from rvz.models.sampler import SamplerKind
from rvz.models.sampler import sample as sample_generator

SSIM_WINDOW_SIZE = 11
SSIM_SIGMA = 1.5
SSIM_C1 = 0.01**2
SSIM_C2 = 0.03**2
PSNR_MSE_FLOOR = 1e-10
_UNIT_RANGE_TOL = 1e-3
G4_DRIFT_RATIO_THRESHOLD = 1.3  # SPEC §11.1 G4 初值：第 10 步 LPIPS <= 1.3 * 第 1 步
_GENERATOR_STAGES = ("fm", "fm_rec", "meanflow", "lora")

EvalModel = RegressBaseline | Generator
AblationMode = Literal["none", "no_pose", "no_time", "drop_1cam", "drop_2cam"]


class LpipsEvaluator(Protocol):
    """LPIPS 评估协议（输入 `[-1, 1]` 范围的 `(B, 3, H, W)`，输出 `(B,)` 或可压平的每样本分数）。"""

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class LoadedCheckpoint:
    """加载后的评估模型包；M6 lora 阶段额外携带在线 LoRA 编码器与采样器类型。"""

    stage: str
    model: EvalModel
    using_ema: bool
    sampler_kind: SamplerKind
    encoder: FrozenEncoder | None = None


@dataclass(frozen=True)
class EvalReport:
    name: str
    split: str
    num_samples: int
    lpips: MetricSummary
    psnr: MetricSummary
    ssim: MetricSummary
    platform: str
    git_hash: str | None
    timestamp: str
    checkpoint: str | None = None
    use_ema: bool | None = None
    sample_steps: int | None = None
    rvz_version: str = ""
    ablation: str = "none"
    buckets: dict[str, dict[str, BucketStats]] | None = None
    foreground_metrics: dict[str, dict[str, float | int]] | None = None


def git_hash() -> str | None:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else None


def to_unit_range(images: torch.Tensor) -> torch.Tensor:
    """将生成器/样本的 `[-1, 1]` 图像转换到评估所需的 `[0, 1]` 范围。"""
    return ((images.float() + 1.0) * 0.5).clamp(0.0, 1.0)


def _prepare_unit_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """校验指标输入形状与 `[0, 1]` 值域，防止误传 `[-1, 1]`。"""
    if a.shape != b.shape:
        raise AssertionError(f"输入形状必须一致：{tuple(a.shape)} vs {tuple(b.shape)}")
    if a.ndim == 3:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
    assert a.ndim == 4 and a.shape[1] == 3, f"期望 (B,3,H,W) 或 (3,H,W)，实际 {tuple(a.shape)}"
    a_f = a.float()
    b_f = b.float()
    assert torch.isfinite(a_f).all() and torch.isfinite(b_f).all(), "指标输入含非有限值"
    if float(a_f.min().item()) < -_UNIT_RANGE_TOL or float(a_f.max().item()) > 1.0 + _UNIT_RANGE_TOL:
        raise ValueError(f"a 必须在 [0, 1] 范围内，实际 [{a_f.min().item():.4f}, {a_f.max().item():.4f}]")
    if float(b_f.min().item()) < -_UNIT_RANGE_TOL or float(b_f.max().item()) > 1.0 + _UNIT_RANGE_TOL:
        raise ValueError(f"b 必须在 [0, 1] 范围内，实际 [{b_f.min().item():.4f}, {b_f.max().item():.4f}]")
    return a_f.clamp(0.0, 1.0), b_f.clamp(0.0, 1.0)


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """在 `[0, 1]` 范围计算逐样本 PSNR（dB），形状 `(B,)`。"""
    x, y = _prepare_unit_pair(a, b)
    mse = (x - y).square().mean(dim=(1, 2, 3)).clamp(min=PSNR_MSE_FLOOR)
    return -10.0 * torch.log10(mse)


def _gaussian_window(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(SSIM_WINDOW_SIZE, device=device, dtype=dtype) - (SSIM_WINDOW_SIZE - 1) / 2.0
    kernel_1d = torch.exp(-(coords.square()) / (2.0 * SSIM_SIGMA * SSIM_SIGMA))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.view(1, 1, SSIM_WINDOW_SIZE, SSIM_WINDOW_SIZE).expand(3, 1, SSIM_WINDOW_SIZE, SSIM_WINDOW_SIZE)


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """按 SPEC §7.1（Gaussian 11×11，σ=1.5，RGB 通道均值）计算逐样本 SSIM，形状 `(B,)`。"""
    x, y = _prepare_unit_pair(a, b)
    window = _gaussian_window(x.device, x.dtype)
    pad = SSIM_WINDOW_SIZE // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=3)
    mu_y = F.conv2d(y, window, padding=pad, groups=3)
    mu_x2 = mu_x.square()
    mu_y2 = mu_y.square()
    mu_xy = mu_x * mu_y
    sigma_x2 = (F.conv2d(x * x, window, padding=pad, groups=3) - mu_x2).clamp(min=0.0)
    sigma_y2 = (F.conv2d(y * y, window, padding=pad, groups=3) - mu_y2).clamp(min=0.0)
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=3) - mu_xy
    numerator = (2.0 * mu_xy + SSIM_C1) * (2.0 * sigma_xy + SSIM_C2)
    denominator = (mu_x2 + mu_y2 + SSIM_C1) * (sigma_x2 + sigma_y2 + SSIM_C2)
    return (numerator / denominator).mean(dim=(1, 2, 3))


def make_lpips_metric(device: torch.device) -> LpipsEvaluator:
    """构建冻结的 VGG LPIPS 评估器。"""
    net = lpips.LPIPS(net="vgg", verbose=False).to(device)
    net.requires_grad_(False)
    net.eval()
    return net


def lpips_score(a: torch.Tensor, b: torch.Tensor, *, metric: LpipsEvaluator | None = None) -> torch.Tensor:
    """在 `[0, 1]` 范围计算逐样本 VGG LPIPS，形状 `(B,)`。"""
    x, y = _prepare_unit_pair(a, b)
    evaluator = metric if metric is not None else make_lpips_metric(x.device)
    with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
        raw = evaluator(x * 2.0 - 1.0, y * 2.0 - 1.0)
    return raw.reshape(x.shape[0]).float()


def baseline_copy_nearest_cam(sample: Sample) -> torch.Tensor:
    """SPEC §7.2 基线：选当前时刻光轴与无人机夹角最小的小车相机，缩放到无人机分辨率并输出 `[-1, 1]`。"""
    assert sample.ctx_rgb is not None, "copy_nearest_cam 需要 use_cache=False 的 ctx_rgb"
    ctx_axes = sample.ctx_T_tgt[-1, :, :3, 2]
    tgt_axis = sample.tgt_T[:3, 2]
    nearest_cam = int(torch.argmax(ctx_axes @ tgt_axis).item())
    selected = sample.ctx_rgb[-1, nearest_cam].unsqueeze(0)
    target_hw = (int(sample.tgt_rgb.shape[1]), int(sample.tgt_rgb.shape[2]))
    if selected.shape[-2:] != target_hw:
        selected = F.interpolate(selected, size=target_hw, mode="bilinear", align_corners=False)
    return selected.squeeze(0).mul(2.0).sub(1.0).clamp(-1.0, 1.0)


@dataclass
class _ForegroundAccumulator:
    """累计单个前景类别的像素占比、掩码 PSNR 与紧致包围盒 LPIPS。"""

    ratios: list[float]
    psnrs: list[float]
    lpipses: list[float]


def _make_fg_accumulators() -> dict[str, _ForegroundAccumulator]:
    return {
        "all_foreground": _ForegroundAccumulator(ratios=[], psnrs=[], lpipses=[]),
        "dynamic_only": _ForegroundAccumulator(ratios=[], psnrs=[], lpipses=[]),
    }


def _update_fg_accumulators(
    accumulators: dict[str, _ForegroundAccumulator],
    pred_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    fg_mask: torch.Tensor,
    metric: LpipsEvaluator,
) -> None:
    """按全前景（>0）与动态物体（==2）掩码累计指标；少于 16 像素时仅统计占比，不计入均值波动。"""
    batch, _, height, width = pred_unit.shape
    total_pixels = float(height * width)
    masks_by_key = {
        "all_foreground": fg_mask > 0,
        "dynamic_only": fg_mask == 2,
    }
    for key, mask_batch in masks_by_key.items():
        acc = accumulators[key]
        for idx in range(batch):
            mask = mask_batch[idx]
            pixel_count = int(mask.sum().item())
            acc.ratios.append(pixel_count / total_pixels)
            if pixel_count < 16:
                continue
            p_pix = pred_unit[idx, :, mask]
            t_pix = tgt_unit[idx, :, mask]
            mse = float((p_pix - t_pix).square().mean().clamp(min=PSNR_MSE_FLOOR).item())
            acc.psnrs.append(-10.0 * math.log10(mse))

            ys, xs = torch.where(mask)
            y0 = max(0, int(ys.min().item()) - 8)
            y1 = min(height, int(ys.max().item()) + 9)
            x0 = max(0, int(xs.min().item()) - 8)
            x1 = min(width, int(xs.max().item()) + 9)
            pred_crop = pred_unit[idx : idx + 1, :, y0:y1, x0:x1]
            tgt_crop = tgt_unit[idx : idx + 1, :, y0:y1, x0:x1]
            ch, cw = pred_crop.shape[-2:]
            if ch < 64 or cw < 64:
                target_size = (max(64, ch), max(64, cw))
                pred_crop = F.interpolate(pred_crop, size=target_size, mode="bilinear", align_corners=False)
                tgt_crop = F.interpolate(tgt_crop, size=target_size, mode="bilinear", align_corners=False)
            acc.lpipses.append(float(lpips_score(pred_crop, tgt_crop, metric=metric).item()))


def _finalize_fg_metrics(
    accumulators: dict[str, _ForegroundAccumulator],
) -> dict[str, dict[str, float | int]] | None:
    out: dict[str, dict[str, float | int]] = {}
    for key, acc in accumulators.items():
        if not acc.psnrs:
            continue
        lpips_sum = summarize_values(acc.lpipses)
        psnr_sum = summarize_values(acc.psnrs)
        ratio_mean = sum(acc.ratios) / max(1, len(acc.ratios))
        out[key] = {
            "num_samples": len(acc.psnrs),
            "pixel_ratio": round(ratio_mean, 6),
            "lpips_mean": lpips_sum.mean,
            "lpips_std": lpips_sum.std,
            "psnr_mean": psnr_sum.mean,
            "psnr_std": psnr_sum.std,
        }
    return out if out else None


def load_checkpoint_bundle(
    checkpoint_path: str | Path,
    *,
    use_ema: bool = True,
    device: torch.device | None = None,
    encoder: FrozenEncoder | None = None,
    merge_lora: bool = False,
) -> LoadedCheckpoint:
    """加载任意阶段 checkpoint（含 M6 lora 编码器与适配器权重）并置为 eval 模式。"""
    ckpt_file = Path(checkpoint_path)
    checkpoint = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    stage = str(checkpoint["stage"])
    target_device = device if device is not None else get_device()
    model_meta = checkpoint["model_meta"]

    model: EvalModel
    if stage == "regress":
        model = RegressBaseline(**model_meta).to(target_device)
    elif stage in _GENERATOR_STAGES:
        model = Generator(**model_meta).to(target_device)
    else:
        raise ValueError(f"当前仅支持评估 regress/fm/fm_rec/meanflow/lora checkpoint，收到 stage={stage!r}")

    ema_state = checkpoint["ema"]
    using_ema = bool(use_ema and ema_state is not None)
    weights = ema_state if using_ema else checkpoint["model"]
    model.load_state_dict(weights)
    model.eval()

    loaded_encoder: FrozenEncoder | None = None
    if stage == "lora":
        enc_meta = checkpoint.get("encoder_meta")
        lora_weights = (
            checkpoint.get("encoder_lora_ema")
            if (use_ema and checkpoint.get("encoder_lora_ema") is not None)
            else checkpoint.get("encoder_lora")
        )
        if enc_meta is None or lora_weights is None:
            raise ValueError(f"lora checkpoint 缺少 encoder_meta 或 LoRA 权重：{ckpt_file}")
        if encoder is not None:
            loaded_encoder = encoder
        else:
            enc_cfg = EncoderConfig(
                id=str(enc_meta["id"]),
                res=int(enc_meta["res"]),
                pool_2x2=bool(enc_meta["pool_2x2"]),
            )
            loaded_encoder = FrozenEncoder.from_config(enc_cfg)
        if not loaded_encoder.lora_enabled:
            loaded_encoder.enable_lora(int(enc_meta["lora_r"]), int(enc_meta["lora_alpha"]))
        loaded_encoder.load_lora_state_dict(lora_weights)
        if merge_lora:
            loaded_encoder.merge_lora()
        loaded_encoder = loaded_encoder.to(target_device)
        loaded_encoder.eval()

    if stage == "meanflow":
        sampler_kind: SamplerKind = "meanflow"
    elif stage == "lora" and checkpoint.get("lora_base_stage") == "meanflow":
        sampler_kind = "meanflow"
    else:
        sampler_kind = "fm"
    return LoadedCheckpoint(
        stage=stage,
        model=model,
        using_ema=using_ema,
        sampler_kind=sampler_kind,
        encoder=loaded_encoder,
    )


def load_checkpoint_model(
    checkpoint_path: str | Path,
    *,
    use_ema: bool = True,
    device: torch.device | None = None,
) -> tuple[str, EvalModel, bool]:
    """加载 checkpoint（优先使用 EMA 权重）并置为 eval 模式。"""
    bundle = load_checkpoint_bundle(checkpoint_path, use_ema=use_ema, device=device)
    return bundle.stage, bundle.model, bundle.using_ema


def _resolve_batch_ctx_feats(
    batch: SampleBatch,
    limit: int,
    encoder: FrozenEncoder | None,
) -> torch.Tensor:
    if batch.ctx_feats is not None:
        return batch.ctx_feats[:limit]
    if batch.ctx_rgb is None or encoder is None:
        raise ValueError("离线特征缺失且未提供在线编码器，无法提取上下文特征")
    rgb = batch.ctx_rgb[:limit]
    n, num_steps, num_cams, channels, height, width = rgb.shape
    flat = rgb.reshape(n * num_steps * num_cams, channels, height, width)
    feats = encoder.encode(flat)
    return feats.view(n, num_steps, num_cams, encoder.num_patches, encoder.embed_dim)


def _apply_eval_ablation(
    ctx_feats: torch.Tensor,
    ctx_T_tgt: torch.Tensor,
    meta: Sequence[dict[str, int]],
    ablation: AblationMode,
) -> tuple[torch.Tensor, torch.Tensor]:
    if ablation == "none" or ablation == "no_pose":
        return ctx_feats, ctx_T_tgt
    if ablation == "no_time":
        return (
            ctx_feats[:, -1:].expand_as(ctx_feats),
            ctx_T_tgt[:, -1:].expand_as(ctx_T_tgt),
        )
    if ablation in ("drop_1cam", "drop_2cam"):
        # 按样本元信息确定性选择屏蔽相机，确保不同模型在相同样本上屏蔽完全一致的相机。
        dropped = ctx_feats.clone()
        n_drop = 1 if ablation == "drop_1cam" else 2
        for idx, item in enumerate(meta):
            base_cam = (int(item["seed"]) + int(item["t"])) % 4
            for offset in range(n_drop):
                dropped[idx, :, (base_cam + offset) % 4] = 0.0
        return dropped, ctx_T_tgt
    raise ValueError(f"不支持的消融模式：{ablation!r}")


def predict_batch(
    stage: str,
    model: EvalModel,
    batch: SampleBatch,
    *,
    steps: int = 50,
    limit: int | None = None,
    generator: torch.Generator | None = None,
    prev: torch.Tensor | None = None,
    prev_noise: torch.Tensor | None = None,
    prev_mask: torch.Tensor | None = None,
    encoder: FrozenEncoder | None = None,
    sampler_kind: SamplerKind | None = None,
    precomputed_ctx_feats: torch.Tensor | None = None,
    ablation: AblationMode = "none",
) -> torch.Tensor:
    """对一个 SampleBatch 执行模型前向或 Flow Matching / MeanFlow 采样，返回 `[-1, 1]` 预测 `(B, 3, Hd, Wd)`。"""
    n = batch.tgt_rgb.shape[0] if limit is None else min(batch.tgt_rgb.shape[0], limit)
    ctx_feats = (
        precomputed_ctx_feats[:n] if precomputed_ctx_feats is not None else _resolve_batch_ctx_feats(batch, n, encoder)
    )
    ctx_T_tgt = batch.ctx_T_tgt[:n]
    ctx_feats, ctx_T_tgt = _apply_eval_ablation(ctx_feats, ctx_T_tgt, batch.meta[:n], ablation)
    K_ctx = batch.K_ctx[:n]
    tgt_T = batch.tgt_T[:n]
    K_tgt = batch.K_tgt[:n]

    if stage == "regress":
        assert isinstance(model, RegressBaseline)
        with autocast_ctx(ctx_feats.device):
            return model(ctx_feats, ctx_T_tgt, tgt_T, K_tgt)
    assert stage in _GENERATOR_STAGES and isinstance(model, Generator)
    cond = build_condition(
        ctx_feats,
        ctx_T_tgt,
        K_ctx,
        tgt_T,
        K_tgt,
        encoder_res=model.encoder_res,
        drone_res=model.drone_res,
        tgt_patch=model.patch,
        prev=prev[:n] if prev is not None else None,
        prev_T=batch.prev_T[:n] if prev is not None else None,
        prev_noise=prev_noise[:n] if prev_noise is not None else None,
        prev_mask=prev_mask[:n] if prev_mask is not None else None,
    )
    if ablation == "no_pose":
        cond = GeneratorCondition(
            ctx_feats=cond.ctx_feats,
            rays_ctx=torch.zeros_like(cond.rays_ctx),
            rays_tgt=torch.zeros_like(cond.rays_tgt),
            prev=cond.prev,
            rays_prev=torch.zeros_like(cond.rays_prev) if cond.rays_prev is not None else None,
            prev_noise=cond.prev_noise,
            prev_mask=cond.prev_mask,
        )
    resolved_kind: SamplerKind = (
        sampler_kind if sampler_kind is not None else ("meanflow" if stage == "meanflow" else "fm")
    )
    return sample_generator(model, cond, steps=steps, kind=resolved_kind, generator=generator)


def _collect_bucket_metas(dataset: EpisodeDataset, total: int) -> list[SampleBucketMeta]:
    base_fields = [dataset.sample_bucket_fields(idx) for idx in range(total)]
    azimuths = [dataset.sample_view_azimuth_deg(idx) for idx in range(total)]
    has_non_rear = any(abs(az) < 135.0 for az in azimuths)
    return [
        SampleBucketMeta(*fields, view_azimuth_deg=(az if has_non_rear else None))
        for fields, az in zip(base_fields, azimuths, strict=True)
    ]


def _write_report(report: EvalReport, out_dir: str | Path | None) -> None:
    if out_dir is None:
        return
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "report.json").write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def evaluate_copy_nearest_cam(
    cfg: Config,
    *,
    split: SplitName = "val",
    seeds: Sequence[int] | None = None,
    out_dir: str | Path | None = None,
    max_samples: int | None = None,
    compute_buckets: bool = False,
    lpips_metric: LpipsEvaluator | None = None,
    device: torch.device | None = None,
) -> EvalReport:
    """在指定划分上计算 `copy_nearest_cam` 基线的全部指标并可选输出分桶与 report.json。"""
    target_device = device if device is not None else get_device()
    dataset = make_dataset(cfg, split=split, use_cache=False, seeds=seeds)
    metric = lpips_metric if lpips_metric is not None else make_lpips_metric(target_device)

    total = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    batch_size = min(cfg.train.batch, max(1, total))
    lpips_vals: list[float] = []
    psnr_vals: list[float] = []
    ssim_vals: list[float] = []
    preds_buf: list[torch.Tensor] = []
    tgts_buf: list[torch.Tensor] = []
    fg_buf: list[torch.Tensor] = []
    fg_acc = _make_fg_accumulators()

    for idx in range(total):
        sample = dataset[idx]
        preds_buf.append(baseline_copy_nearest_cam(sample))
        tgts_buf.append(sample.tgt_rgb)
        if sample.fg_mask is not None:
            fg_buf.append(sample.fg_mask)
        if len(preds_buf) == batch_size or idx == total - 1:
            pred_unit = to_unit_range(torch.stack(preds_buf, dim=0).to(target_device))
            tgt_unit = to_unit_range(torch.stack(tgts_buf, dim=0).to(target_device))
            lpips_vals.extend(lpips_score(pred_unit, tgt_unit, metric=metric).cpu().tolist())
            psnr_vals.extend(psnr(pred_unit, tgt_unit).cpu().tolist())
            ssim_vals.extend(ssim(pred_unit, tgt_unit).cpu().tolist())
            if len(fg_buf) == len(preds_buf):
                fg_tensor = torch.stack(fg_buf, dim=0).to(target_device)
                _update_fg_accumulators(fg_acc, pred_unit, tgt_unit, fg_tensor, metric)
            preds_buf.clear()
            tgts_buf.clear()
            fg_buf.clear()

    buckets = (
        aggregate_buckets(_collect_bucket_metas(dataset, total), lpips_vals, psnr_vals, ssim_vals)
        if compute_buckets
        else None
    )
    report = EvalReport(
        name="copy_nearest_cam",
        split=split if seeds is None else f"seeds({len(seeds)})",
        num_samples=total,
        lpips=summarize_values(lpips_vals),
        psnr=summarize_values(psnr_vals),
        ssim=summarize_values(ssim_vals),
        platform=f"{sys.platform}-{platform.machine()}",
        git_hash=git_hash(),
        timestamp=datetime.now(UTC).isoformat(),
        rvz_version=importlib.metadata.version("reality-view-zero"),
        buckets=buckets,
        foreground_metrics=_finalize_fg_metrics(fg_acc),
    )
    _write_report(report, out_dir)
    return report


def _evaluate_loaded_bundle(
    bundle: LoadedCheckpoint,
    checkpoint_path: str | Path,
    dataset: EpisodeDataset,
    loader: DataLoader[SampleBatch],
    *,
    total: int,
    split_label: str,
    steps_list: Sequence[int],
    sample_seed: int,
    metric: LpipsEvaluator,
    ablation: AblationMode,
    compute_buckets: bool,
    device: torch.device,
) -> list[EvalReport]:
    gens = {step_count: torch.Generator().manual_seed(sample_seed) for step_count in steps_list}
    lpips_map: dict[int, list[float]] = {step_count: [] for step_count in steps_list}
    psnr_map: dict[int, list[float]] = {step_count: [] for step_count in steps_list}
    ssim_map: dict[int, list[float]] = {step_count: [] for step_count in steps_list}
    fg_acc_map: dict[int, dict[str, _ForegroundAccumulator]] = {
        step_count: _make_fg_accumulators() for step_count in steps_list
    }
    seen = 0
    with torch.no_grad():
        for batch in loader:
            if seen >= total:
                break
            remaining = total - seen
            batch = batch.to(device)
            ctx_feats = _resolve_batch_ctx_feats(batch, min(batch.tgt_rgb.shape[0], remaining), bundle.encoder)
            tgt_unit = to_unit_range(batch.tgt_rgb[:remaining])
            fg_slice = batch.fg_mask[:remaining] if batch.fg_mask is not None else None
            for step_count in steps_list:
                pred = predict_batch(
                    bundle.stage,
                    bundle.model,
                    batch,
                    steps=step_count,
                    limit=remaining,
                    generator=gens[step_count],
                    encoder=bundle.encoder,
                    sampler_kind=bundle.sampler_kind,
                    precomputed_ctx_feats=ctx_feats,
                    ablation=ablation,
                )
                pred_unit = to_unit_range(pred)
                lpips_map[step_count].extend(lpips_score(pred_unit, tgt_unit, metric=metric).cpu().tolist())
                psnr_map[step_count].extend(psnr(pred_unit, tgt_unit).cpu().tolist())
                ssim_map[step_count].extend(ssim(pred_unit, tgt_unit).cpu().tolist())
                if fg_slice is not None:
                    _update_fg_accumulators(fg_acc_map[step_count], pred_unit, tgt_unit, fg_slice, metric)
            seen += int(tgt_unit.shape[0])

    bucket_metas = _collect_bucket_metas(dataset, seen) if compute_buckets else None
    platform_tag = f"{sys.platform}-{platform.machine()}"
    cur_hash = git_hash()
    rvz_ver = importlib.metadata.version("reality-view-zero")
    return [
        EvalReport(
            name=bundle.stage,
            split=split_label,
            num_samples=seen,
            lpips=summarize_values(lpips_map[step_count]),
            psnr=summarize_values(psnr_map[step_count]),
            ssim=summarize_values(ssim_map[step_count]),
            platform=platform_tag,
            git_hash=cur_hash,
            timestamp=datetime.now(UTC).isoformat(),
            checkpoint=str(Path(checkpoint_path)),
            use_ema=bundle.using_ema,
            sample_steps=step_count if bundle.stage in _GENERATOR_STAGES else None,
            rvz_version=rvz_ver,
            ablation=ablation,
            buckets=(
                aggregate_buckets(bucket_metas, lpips_map[step_count], psnr_map[step_count], ssim_map[step_count])
                if bucket_metas is not None
                else None
            ),
            foreground_metrics=_finalize_fg_metrics(fg_acc_map[step_count]),
        )
        for step_count in steps_list
    ]


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    cfg: Config,
    *,
    split: SplitName = "val",
    seeds: Sequence[int] | None = None,
    out_dir: str | Path | None = None,
    use_ema: bool = True,
    steps: int = 50,
    sample_seed: int = 0,
    max_samples: int | None = None,
    ablation: AblationMode = "none",
    compute_buckets: bool = False,
    lpips_metric: LpipsEvaluator | None = None,
    encoder: FrozenEncoder | None = None,
    device: torch.device | None = None,
) -> EvalReport:
    """加载 checkpoint（默认用 EMA 权重）并在指定划分上计算 LPIPS/PSNR/SSIM 与可选分桶。"""
    reports = evaluate_checkpoint_multi_steps(
        checkpoint_path,
        cfg,
        steps_list=[steps],
        split=split,
        seeds=seeds,
        out_dir=out_dir,
        use_ema=use_ema,
        sample_seed=sample_seed,
        max_samples=max_samples,
        ablation=ablation,
        compute_buckets=compute_buckets,
        lpips_metric=lpips_metric,
        encoder=encoder,
        device=device,
    )
    return reports[0]


def evaluate_checkpoint_multi_steps(
    checkpoint_path: str | Path,
    cfg: Config,
    *,
    steps_list: Sequence[int],
    split: SplitName = "val",
    seeds: Sequence[int] | None = None,
    out_dir: str | Path | None = None,
    use_ema: bool = True,
    sample_seed: int = 0,
    max_samples: int | None = None,
    ablation: AblationMode = "none",
    compute_buckets: bool = False,
    lpips_metric: LpipsEvaluator | None = None,
    encoder: FrozenEncoder | None = None,
    device: torch.device | None = None,
) -> list[EvalReport]:
    """复用单次模型、数据集与 LPIPS 骨干，按多个采样步数评估 checkpoint（SPEC §9 `--steps 1,2,4,50`）。"""
    if not steps_list or any(s <= 0 for s in steps_list):
        raise ValueError(f"steps_list 必须为非空正整数序列：{list(steps_list)}")

    target_device = device if device is not None else get_device()
    bundle = load_checkpoint_bundle(checkpoint_path, use_ema=use_ema, device=target_device, encoder=encoder)

    dataset = make_dataset(cfg, split=split, use_cache=bundle.encoder is None, seeds=seeds)
    metric = lpips_metric if lpips_metric is not None else make_lpips_metric(target_device)
    total = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    loader: DataLoader[SampleBatch] = DataLoader(
        dataset,  # type: ignore[arg-type]  # collate_samples 将 Sample 聚合为 SampleBatch
        batch_size=min(cfg.train.batch, max(1, total)),
        shuffle=False,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_samples,
    )
    split_label = split if seeds is None else f"seeds({len(seeds)})"
    reports = _evaluate_loaded_bundle(
        bundle,
        checkpoint_path,
        dataset,
        loader,
        total=total,
        split_label=split_label,
        steps_list=steps_list,
        sample_seed=sample_seed,
        metric=metric,
        ablation=ablation,
        compute_buckets=compute_buckets,
        device=target_device,
    )
    if out_dir is not None:
        if len(reports) == 1:
            _write_report(reports[0], out_dir)
        else:
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            for rep in reports:
                step_tag = rep.sample_steps if rep.sample_steps is not None else 0
                (out_path / f"report_steps_{step_tag}.json").write_text(
                    json.dumps(asdict(rep), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            summary = {
                "name": bundle.stage,
                "split": split_label,
                "checkpoint": str(Path(checkpoint_path)),
                "use_ema": bundle.using_ema,
                "ablation": ablation,
                "steps": list(steps_list),
                "results_by_steps": {
                    str(step_count): asdict(rep) for step_count, rep in zip(steps_list, reports, strict=True)
                },
                "platform": reports[0].platform,
                "git_hash": reports[0].git_hash,
                "timestamp": reports[-1].timestamp,
                "rvz_version": reports[0].rvz_version,
            }
            (out_path / "report.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    return reports
