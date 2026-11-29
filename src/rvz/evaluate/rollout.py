"""M4/M7 自回归滚动漂移与时序闪烁评估（SPEC §7.4、ARCH §5.6）。"""

import importlib.metadata
import json
import platform
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch

from rvz.config import Config
from rvz.data.dataset import EpisodeDataset, SplitName, collate_samples, make_dataset
from rvz.device import get_device
from rvz.evaluate.buckets import MetricSummary, summarize_values
from rvz.evaluate.metrics import (
    _GENERATOR_STAGES,
    G4_DRIFT_RATIO_THRESHOLD,
    AblationMode,
    LpipsEvaluator,
    git_hash,
    load_checkpoint_bundle,
    lpips_score,
    make_lpips_metric,
    predict_batch,
    psnr,
    ssim,
    to_unit_range,
)
from rvz.models.encoder import FrozenEncoder
from rvz.models.generator import Generator, add_prev_noise
from rvz.models.sampler import SamplerKind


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
    temporal_flicker_l1: float | None = None
    temporal_flicker_ratio: float | None = None
    drop_cams: int = 0


def temporal_flicker(
    preds_unit: Sequence[torch.Tensor],
    tgts_unit: Sequence[torch.Tensor],
) -> tuple[float, float]:
    """计算滚动序列的时序一致性：相邻帧预测差分与真值差分的 L1 误差及变化幅度比。"""
    assert len(preds_unit) == len(tgts_unit)
    if len(preds_unit) < 2:
        return 0.0, 1.0
    l1_errors: list[float] = []
    pred_mags: list[float] = []
    gt_mags: list[float] = []
    for idx in range(1, len(preds_unit)):
        pred_diff = preds_unit[idx].float() - preds_unit[idx - 1].float()
        gt_diff = tgts_unit[idx].float() - tgts_unit[idx - 1].float()
        l1_errors.append(float((pred_diff - gt_diff).abs().mean().item()))
        pred_mags.append(float(pred_diff.abs().mean().item()))
        gt_mags.append(float(gt_diff.abs().mean().item()))
    flicker_l1 = sum(l1_errors) / len(l1_errors)
    mean_gt_mag = sum(gt_mags) / len(gt_mags)
    mean_pred_mag = sum(pred_mags) / len(pred_mags)
    flicker_ratio = mean_pred_mag / max(mean_gt_mag, 1e-6)
    return round(flicker_l1, 6), round(flicker_ratio, 6)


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
    encoder: FrozenEncoder | None = None,
    sampler_kind: SamplerKind | None = None,
    drop_cams: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """对一批 `(seed, drone_index)` 轨迹并行自回归滚动 `rollout_steps` 步；按 `model.use_prev` 启用递归。"""
    if start_step < 1 or rollout_steps < 1:
        raise ValueError(f"start_step ({start_step}) 与 rollout_steps ({rollout_steps}) 必须为正整数")
    if not trajectories:
        raise ValueError("trajectories 不能为空")
    if drop_cams not in (0, 1, 2):
        raise ValueError(f"drop_cams 仅支持 0/1/2：{drop_cams}")
    ablation: AblationMode = "none" if drop_cams == 0 else ("drop_1cam" if drop_cams == 1 else "drop_2cam")

    batch_size = len(trajectories)
    results: list[tuple[torch.Tensor, torch.Tensor]] = []
    prev_pred: torch.Tensor | None = None
    with torch.no_grad():
        for offset in range(rollout_steps):
            t_curr = start_step + offset
            samples = [dataset[dataset.find_index(seed, t_curr, drone_idx)] for seed, drone_idx in trajectories]
            batch = collate_samples(samples).to(device)
            if offset == 0 or not model.use_prev:
                pred = predict_batch(
                    stage,
                    model,
                    batch,
                    steps=steps,
                    generator=generator,
                    encoder=encoder,
                    sampler_kind=sampler_kind,
                    ablation=ablation,
                )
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
                    encoder=encoder,
                    sampler_kind=sampler_kind,
                    ablation=ablation,
                )
            prev_pred = pred
            results.append((pred, batch.tgt_rgb))
    return results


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
    encoder: FrozenEncoder | None = None,
    drop_cams: int = 0,
    drift_threshold: float = G4_DRIFT_RATIO_THRESHOLD,
    device: torch.device | None = None,
) -> RolloutReport:
    """SPEC §7.4 递归漂移与时序闪烁评估：按 batch 并行滚动推理 K 步，报告曲线、漂移比与闪烁度。"""
    k_steps = cfg.eval.rollout_steps if rollout_steps is None else rollout_steps
    noise_infer = cfg.eval.prev_noise_infer if prev_noise_infer is None else prev_noise_infer
    if k_steps < 1 or start_step < 1:
        raise ValueError(f"rollout_steps ({k_steps}) 与 start_step ({start_step}) 必须为正整数")
    if not 0.0 <= noise_infer <= 1.0:
        raise ValueError(f"prev_noise_infer 必须在 [0, 1] 内：{noise_infer}")
    if drop_cams not in (0, 1, 2):
        raise ValueError(f"drop_cams 仅支持 0/1/2：{drop_cams}")
    if drift_threshold <= 0.0:
        raise ValueError(f"drift_threshold 必须为正数：{drift_threshold}")

    target_device = device if device is not None else get_device()
    bundle = load_checkpoint_bundle(checkpoint_path, use_ema=use_ema, device=target_device, encoder=encoder)
    stage, model, using_ema = bundle.stage, bundle.model, bundle.using_ema
    if stage not in _GENERATOR_STAGES or not isinstance(model, Generator):
        raise ValueError(f"滚动漂移评估仅支持 fm/fm_rec/meanflow/lora checkpoint，收到 stage={stage!r}")

    dataset = make_dataset(cfg, split=split, use_cache=bundle.encoder is None, seeds=seeds)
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
    flicker_l1_weighted = 0.0
    flicker_ratio_weighted = 0.0
    total_traj = 0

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
            encoder=bundle.encoder,
            sampler_kind=bundle.sampler_kind,
            drop_cams=drop_cams,
        )
        preds_seq: list[torch.Tensor] = []
        tgts_seq: list[torch.Tensor] = []
        for step_offset, (pred, tgt) in enumerate(step_pairs):
            pred_unit = to_unit_range(pred)
            tgt_unit = to_unit_range(tgt)
            preds_seq.append(pred_unit)
            tgts_seq.append(tgt_unit)
            step_lpips[step_offset].extend(lpips_score(pred_unit, tgt_unit, metric=metric).cpu().tolist())
            step_psnr[step_offset].extend(psnr(pred_unit, tgt_unit).cpu().tolist())
            step_ssim[step_offset].extend(ssim(pred_unit, tgt_unit).cpu().tolist())
        chunk_l1, chunk_ratio = temporal_flicker(preds_seq, tgts_seq)
        flicker_l1_weighted += chunk_l1 * len(chunk)
        flicker_ratio_weighted += chunk_ratio * len(chunk)
        total_traj += len(chunk)

    per_step = [
        RolloutStepMetrics(
            step_idx=offset + 1,
            lpips=summarize_values(step_lpips[offset]),
            psnr=summarize_values(step_psnr[offset]),
            ssim=summarize_values(step_ssim[offset]),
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
        overall_lpips=summarize_values(all_lpips),
        overall_psnr=summarize_values(all_psnr),
        overall_ssim=summarize_values(all_ssim),
        step1_lpips=step1_lpips,
        stepK_lpips=step_k_lpips,
        drift_ratio=drift_ratio,
        drift_threshold=drift_threshold,
        drift_passed=drift_ratio <= drift_threshold,
        platform=f"{sys.platform}-{platform.machine()}",
        git_hash=git_hash(),
        timestamp=datetime.now(UTC).isoformat(),
        checkpoint=str(Path(checkpoint_path)),
        use_ema=using_ema,
        rvz_version=importlib.metadata.version("reality-view-zero"),
        temporal_flicker_l1=round(flicker_l1_weighted / max(total_traj, 1), 6),
        temporal_flicker_ratio=round(flicker_ratio_weighted / max(total_traj, 1), 6),
        drop_cams=drop_cams,
    )
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "rollout_report.json").write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report
