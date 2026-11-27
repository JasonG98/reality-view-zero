"""评估指标（LPIPS/PSNR/SSIM）与 M2/M3 基线及 checkpoint 评估（SPEC §7.1–7.2、ARCH §5.6）。"""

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
from typing import Protocol

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rvz.config import Config
from rvz.data.dataset import EpisodeDataset, Sample, SampleBatch, SplitName, collate_samples, make_dataset
from rvz.device import autocast_ctx, get_device
from rvz.models.generator import Generator, add_prev_noise, build_condition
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
_GENERATOR_STAGES = ("fm", "fm_rec", "meanflow")

EvalModel = RegressBaseline | Generator


class LpipsEvaluator(Protocol):
    """LPIPS 评估协议（输入 `[-1, 1]` 范围的 `(B, 3, H, W)`，输出 `(B,)` 或可压平的每样本分数）。"""

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class MetricSummary:
    mean: float
    std: float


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


@dataclass(frozen=True)
class RolloutStepMetrics:
    step_idx: int
    lpips: MetricSummary
    psnr: MetricSummary
    ssim: MetricSummary


@dataclass(frozen=True)
class RolloutReport:
    name: str
    split: str
    num_trajectories: int
    rollout_steps: int
    start_step: int
    sample_steps: int
    prev_noise_infer: float | None
    per_step: list[RolloutStepMetrics]
    overall_lpips: MetricSummary
    overall_psnr: MetricSummary
    overall_ssim: MetricSummary
    step1_lpips: float
    stepK_lpips: float
    drift_ratio: float
    drift_threshold: float
    drift_passed: bool
    platform: str
    git_hash: str | None
    timestamp: str
    checkpoint: str
    use_ema: bool
    rvz_version: str = ""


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
    # OpenCV 相机系光轴为 +z，即位姿矩阵旋转部分的第 3 列。
    ctx_axes = sample.ctx_T_tgt[1, :, :3, 2]
    tgt_axis = sample.tgt_T[:3, 2]
    cos_sim = ctx_axes @ tgt_axis
    nearest_cam = int(torch.argmax(cos_sim).item())
    selected = sample.ctx_rgb[1, nearest_cam].unsqueeze(0)
    target_hw = (int(sample.tgt_rgb.shape[1]), int(sample.tgt_rgb.shape[2]))
    if selected.shape[-2:] != target_hw:
        selected = F.interpolate(selected, size=target_hw, mode="bilinear", align_corners=False)
    return selected.squeeze(0).mul(2.0).sub(1.0).clamp(-1.0, 1.0)


def load_checkpoint_model(
    checkpoint_path: str | Path,
    *,
    use_ema: bool = True,
    device: torch.device | None = None,
) -> tuple[str, EvalModel, bool]:
    """加载 regress 或 fm checkpoint（优先使用 EMA 权重）并置为 eval 模式。"""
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
        raise ValueError(f"当前仅支持评估 regress/fm/fm_rec/meanflow checkpoint，收到 stage={stage!r}")

    ema_state = checkpoint["ema"]
    using_ema = bool(use_ema and ema_state is not None)
    weights = ema_state if using_ema else checkpoint["model"]
    model.load_state_dict(weights)
    model.eval()
    return stage, model, using_ema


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
) -> torch.Tensor:
    """对一个 SampleBatch 执行模型前向或 Flow Matching / MeanFlow 采样，返回 `[-1, 1]` 预测 `(B, 3, Hd, Wd)`。"""
    assert batch.ctx_feats is not None
    n = batch.tgt_rgb.shape[0] if limit is None else min(batch.tgt_rgb.shape[0], limit)
    ctx_feats = batch.ctx_feats[:n]
    ctx_T_tgt = batch.ctx_T_tgt[:n]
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
    sampler_kind: SamplerKind = "meanflow" if stage == "meanflow" else "fm"
    return sample_generator(model, cond, steps=steps, kind=sampler_kind, generator=generator)


def rollout_trajectories_batch(
    stage: str,
    model: Generator,
    dataset: EpisodeDataset,
    trajectories: Sequence[tuple[int, int]],
    *,
    start_step: int,
    rollout_steps: int,
    steps: int,
    prev_noise_infer: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """对一批 `(seed, drone_index)` 轨迹并行自回归滚动 `rollout_steps` 步；按 `model.use_prev` 启用递归。"""
    if start_step < 1 or rollout_steps < 1:
        raise ValueError(f"start_step ({start_step}) 与 rollout_steps ({rollout_steps}) 必须为正整数")
    if not trajectories:
        raise ValueError("trajectories 不能为空")

    batch_size = len(trajectories)
    results: list[tuple[torch.Tensor, torch.Tensor]] = []
    prev_pred: torch.Tensor | None = None
    with torch.no_grad():
        for offset in range(rollout_steps):
            t_curr = start_step + offset
            samples = [dataset[dataset.find_index(seed, t_curr, drone_idx)] for seed, drone_idx in trajectories]
            batch = collate_samples(samples).to(device)
            if offset == 0 or not model.use_prev:
                pred = predict_batch(stage, model, batch, steps=steps, generator=generator)
            else:
                assert prev_pred is not None
                noise_level = torch.full((batch_size,), prev_noise_infer, device=device, dtype=torch.float32)
                prev_noisy = add_prev_noise(prev_pred, noise_level, generator=generator)
                pred = predict_batch(
                    stage,
                    model,
                    batch,
                    steps=steps,
                    generator=generator,
                    prev=prev_noisy,
                    prev_noise=noise_level,
                )
            prev_pred = pred
            results.append((pred, batch.tgt_rgb))
    return results


def _git_hash() -> str | None:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else None


def _summarize(values: list[float]) -> MetricSummary:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    assert math.isfinite(mean) and math.isfinite(std)
    return MetricSummary(mean=round(mean, 6), std=round(std, 6))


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
    lpips_metric: LpipsEvaluator | None = None,
    device: torch.device | None = None,
) -> EvalReport:
    """在指定划分上计算 `copy_nearest_cam` 基线的全部指标并可选写入 report.json。"""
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

    for idx in range(total):
        sample = dataset[idx]
        preds_buf.append(baseline_copy_nearest_cam(sample))
        tgts_buf.append(sample.tgt_rgb)
        if len(preds_buf) == batch_size or idx == total - 1:
            pred_unit = to_unit_range(torch.stack(preds_buf, dim=0).to(target_device))
            tgt_unit = to_unit_range(torch.stack(tgts_buf, dim=0).to(target_device))
            lpips_vals.extend(lpips_score(pred_unit, tgt_unit, metric=metric).cpu().tolist())
            psnr_vals.extend(psnr(pred_unit, tgt_unit).cpu().tolist())
            ssim_vals.extend(ssim(pred_unit, tgt_unit).cpu().tolist())
            preds_buf.clear()
            tgts_buf.clear()

    report = EvalReport(
        name="copy_nearest_cam",
        split=split if seeds is None else f"seeds({len(seeds)})",
        num_samples=total,
        lpips=_summarize(lpips_vals),
        psnr=_summarize(psnr_vals),
        ssim=_summarize(ssim_vals),
        platform=f"{sys.platform}-{platform.machine()}",
        git_hash=_git_hash(),
        timestamp=datetime.now(UTC).isoformat(),
        rvz_version=importlib.metadata.version("reality-view-zero"),
    )
    _write_report(report, out_dir)
    return report


def _evaluate_loaded_model(
    stage: str,
    model: EvalModel,
    using_ema: bool,
    checkpoint_path: str | Path,
    loader: DataLoader[SampleBatch],
    *,
    total: int,
    split_label: str,
    steps: int,
    sample_seed: int,
    metric: LpipsEvaluator,
    device: torch.device,
) -> EvalReport:
    sample_gen = torch.Generator().manual_seed(sample_seed)
    lpips_vals: list[float] = []
    psnr_vals: list[float] = []
    ssim_vals: list[float] = []
    seen = 0
    with torch.no_grad():
        for batch in loader:
            if seen >= total:
                break
            remaining = total - seen
            batch = batch.to(device)
            pred = predict_batch(stage, model, batch, steps=steps, limit=remaining, generator=sample_gen)
            pred_unit = to_unit_range(pred)
            tgt_unit = to_unit_range(batch.tgt_rgb[:remaining])
            lpips_vals.extend(lpips_score(pred_unit, tgt_unit, metric=metric).cpu().tolist())
            psnr_vals.extend(psnr(pred_unit, tgt_unit).cpu().tolist())
            ssim_vals.extend(ssim(pred_unit, tgt_unit).cpu().tolist())
            seen += int(pred_unit.shape[0])

    return EvalReport(
        name=stage,
        split=split_label,
        num_samples=seen,
        lpips=_summarize(lpips_vals),
        psnr=_summarize(psnr_vals),
        ssim=_summarize(ssim_vals),
        platform=f"{sys.platform}-{platform.machine()}",
        git_hash=_git_hash(),
        timestamp=datetime.now(UTC).isoformat(),
        checkpoint=str(Path(checkpoint_path)),
        use_ema=using_ema,
        sample_steps=steps if stage in _GENERATOR_STAGES else None,
        rvz_version=importlib.metadata.version("reality-view-zero"),
    )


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
    lpips_metric: LpipsEvaluator | None = None,
    device: torch.device | None = None,
) -> EvalReport:
    """加载 checkpoint（默认用 EMA 权重）并在指定划分上计算 LPIPS/PSNR/SSIM。"""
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
        lpips_metric=lpips_metric,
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
    lpips_metric: LpipsEvaluator | None = None,
    device: torch.device | None = None,
) -> list[EvalReport]:
    """复⽤单次模型、数据集与 LPIPS 骨干，按多个采样步数评估 checkpoint（SPEC §9 `--steps 1,2,4,50`）。"""
    if not steps_list or any(s <= 0 for s in steps_list):
        raise ValueError(f"steps_list 必须为非空正整数序列：{list(steps_list)}")

    target_device = device if device is not None else get_device()
    stage, model, using_ema = load_checkpoint_model(checkpoint_path, use_ema=use_ema, device=target_device)

    dataset = make_dataset(cfg, split=split, use_cache=True, seeds=seeds)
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
    reports = [
        _evaluate_loaded_model(
            stage,
            model,
            using_ema,
            checkpoint_path,
            loader,
            total=total,
            split_label=split_label,
            steps=step_count,
            sample_seed=sample_seed,
            metric=metric,
            device=target_device,
        )
        for step_count in steps_list
    ]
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
                "name": stage,
                "split": split_label,
                "checkpoint": str(Path(checkpoint_path)),
                "use_ema": using_ema,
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


def evaluate_rollout(
    checkpoint_path: str | Path,
    cfg: Config,
    *,
    split: SplitName = "val",
    seeds: Sequence[int] | None = None,
    out_dir: str | Path | None = None,
    use_ema: bool = True,
    steps: int = 50,
    rollout_steps: int | None = None,
    start_step: int = 1,
    prev_noise_infer: float | None = None,
    sample_seed: int = 0,
    max_trajectories: int | None = None,
    lpips_metric: LpipsEvaluator | None = None,
    device: torch.device | None = None,
) -> RolloutReport:
    """SPEC §7.4 递归漂移评估：按 batch 并行滚动推理 K 步，报告各步 LPIPS/PSNR/SSIM 曲线与漂移比值。"""
    k_steps = cfg.eval.rollout_steps if rollout_steps is None else rollout_steps
    noise_infer = cfg.eval.prev_noise_infer if prev_noise_infer is None else prev_noise_infer
    if k_steps < 1 or start_step < 1:
        raise ValueError(f"rollout_steps ({k_steps}) 与 start_step ({start_step}) 必须为正整数")
    if not 0.0 <= noise_infer <= 1.0:
        raise ValueError(f"prev_noise_infer 必须在 [0, 1] 内：{noise_infer}")

    target_device = device if device is not None else get_device()
    stage, model, using_ema = load_checkpoint_model(checkpoint_path, use_ema=use_ema, device=target_device)
    if stage not in _GENERATOR_STAGES or not isinstance(model, Generator):
        raise ValueError(f"滚动漂移评估仅支持 fm/fm_rec/meanflow checkpoint，收到 stage={stage!r}")

    dataset = make_dataset(cfg, split=split, use_cache=True, seeds=seeds)
    raw_trajs = dataset.trajectories()
    for seed, _drone_idx, num_steps in raw_trajs:
        if start_step + k_steps > num_steps:
            raise ValueError(f"episode seed={seed} 总步数 {num_steps} 不足，无法从 step={start_step} 滚动 {k_steps} 步")
    selected = [(seed, drone_idx) for seed, drone_idx, _ in raw_trajs]
    if max_trajectories is not None:
        selected = selected[:max_trajectories]
    if not selected:
        raise ValueError("没有可评估的无人机轨迹")

    metric = lpips_metric if lpips_metric is not None else make_lpips_metric(target_device)
    sample_gen = torch.Generator().manual_seed(sample_seed)
    batch_size = min(cfg.train.batch, len(selected))

    step_lpips: list[list[float]] = [[] for _ in range(k_steps)]
    step_psnr: list[list[float]] = [[] for _ in range(k_steps)]
    step_ssim: list[list[float]] = [[] for _ in range(k_steps)]

    for batch_start in range(0, len(selected), batch_size):
        chunk = selected[batch_start : batch_start + batch_size]
        step_pairs = rollout_trajectories_batch(
            stage,
            model,
            dataset,
            chunk,
            start_step=start_step,
            rollout_steps=k_steps,
            steps=steps,
            prev_noise_infer=noise_infer,
            device=target_device,
            generator=sample_gen,
        )
        for step_offset, (pred, tgt) in enumerate(step_pairs):
            pred_unit = to_unit_range(pred)
            tgt_unit = to_unit_range(tgt)
            step_lpips[step_offset].extend(lpips_score(pred_unit, tgt_unit, metric=metric).cpu().tolist())
            step_psnr[step_offset].extend(psnr(pred_unit, tgt_unit).cpu().tolist())
            step_ssim[step_offset].extend(ssim(pred_unit, tgt_unit).cpu().tolist())

    per_step = [
        RolloutStepMetrics(
            step_idx=offset + 1,
            lpips=_summarize(step_lpips[offset]),
            psnr=_summarize(step_psnr[offset]),
            ssim=_summarize(step_ssim[offset]),
        )
        for offset in range(k_steps)
    ]
    all_lpips = [v for row in step_lpips for v in row]
    all_psnr = [v for row in step_psnr for v in row]
    all_ssim = [v for row in step_ssim for v in row]
    step1_lpips = per_step[0].lpips.mean
    step_k_lpips = per_step[-1].lpips.mean
    drift_ratio = round(step_k_lpips / max(step1_lpips, 1e-8), 6)

    report = RolloutReport(
        name=stage,
        split=split if seeds is None else f"seeds({len(seeds)})",
        num_trajectories=len(selected),
        rollout_steps=k_steps,
        start_step=start_step,
        sample_steps=steps,
        prev_noise_infer=noise_infer if model.use_prev else None,
        per_step=per_step,
        overall_lpips=_summarize(all_lpips),
        overall_psnr=_summarize(all_psnr),
        overall_ssim=_summarize(all_ssim),
        step1_lpips=step1_lpips,
        stepK_lpips=step_k_lpips,
        drift_ratio=drift_ratio,
        drift_threshold=G4_DRIFT_RATIO_THRESHOLD,
        drift_passed=drift_ratio <= G4_DRIFT_RATIO_THRESHOLD,
        platform=f"{sys.platform}-{platform.machine()}",
        git_hash=_git_hash(),
        timestamp=datetime.now(UTC).isoformat(),
        checkpoint=str(Path(checkpoint_path)),
        use_ema=using_ema,
        rvz_version=importlib.metadata.version("reality-view-zero"),
    )
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "rollout_report.json").write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report
