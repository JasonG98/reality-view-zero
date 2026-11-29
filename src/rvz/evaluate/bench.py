"""延迟与峰值显存基准测试（SPEC §7.5、ARCH §5.6、`rvz bench`）。"""

import importlib.metadata
import json
import math
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from rvz.config import Config
from rvz.data.features import PatchEncoder
from rvz.device import device_name, get_device, peak_memory_mb, reset_peak_memory, sync
from rvz.evaluate.metrics import load_checkpoint_bundle
from rvz.geometry import intrinsics_from_fovy
from rvz.models.encoder import FrozenEncoder
from rvz.models.generator import Generator, GeneratorCondition, build_condition
from rvz.models.sampler import SamplerKind
from rvz.models.sampler import sample as sample_generator

BenchKind = Literal["auto", "fm", "meanflow"]
_DEFAULT_FEAT_DIM = 768
_ENCODER_PATCH_SIZE = 16


@dataclass(frozen=True)
class EncoderLatencyStats:
    encoder_id: str
    num_cams: int
    input_res: int
    warmup: int
    iters: int
    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    fps: float
    peak_memory_mb: float | None


@dataclass(frozen=True)
class LatencyStats:
    steps: int
    kind: SamplerKind
    batch_size: int
    warmup: int
    iters: int
    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    fps: float
    peak_memory_mb: float | None
    end_to_end_ms: float | None = None
    end_to_end_fps: float | None = None


@dataclass(frozen=True)
class BenchReport:
    platform: str
    device: str
    device_name: str
    torch_version: str
    rvz_version: str
    git_hash: str | None
    timestamp: str
    checkpoint: str | None
    stage: str
    use_ema: bool | None
    model_meta: dict[str, int | float | bool]
    params: int
    batch_size: int
    warmup: int
    iters: int
    results: list[LatencyStats]
    encoder_stats: EncoderLatencyStats | None = None
    lora_merged: bool = False


def _git_hash() -> str | None:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else None


def _make_synthetic_bench_condition(gen: Generator, device: torch.device, *, use_prev: bool) -> GeneratorCondition:
    """构造 batch=1 确定性合成几何与特征条件，用于脱离数据盘独立测速。"""
    rng = torch.Generator().manual_seed(0)
    ctx_feats = torch.randn(
        (1, gen.num_ctx_steps, 4, gen.num_ctx_patches, gen.feat_dim), generator=rng, dtype=torch.float32
    ).to(device)
    ctx_T_tgt = (
        torch.eye(4, dtype=torch.float32, device=device)
        .view(1, 1, 1, 4, 4)
        .expand(1, gen.num_ctx_steps, 4, 4, 4)
        .clone()
    )
    K_cam = torch.from_numpy(intrinsics_from_fovy(90.0, gen.encoder_res, gen.encoder_res)).to(device)
    K_ctx = K_cam.view(1, 1, 3, 3).expand(1, 4, 3, 3).clone()
    tgt_T = torch.eye(4, dtype=torch.float32, device=device).view(1, 4, 4).clone()
    tgt_T[:, 0, 3] = -1.6
    tgt_T[:, 2, 3] = 0.8
    K_tgt = torch.from_numpy(intrinsics_from_fovy(90.0, gen.drone_res, gen.drone_res)).to(device).view(1, 3, 3)

    prev: torch.Tensor | None = None
    prev_T: torch.Tensor | None = None
    prev_noise: torch.Tensor | None = None
    if use_prev:
        prev = torch.randn((1, 3, gen.drone_res, gen.drone_res), generator=rng, dtype=torch.float32).to(device)
        prev_T = tgt_T.clone()
        prev_noise = torch.full((1,), 0.15, device=device, dtype=torch.float32)

    return build_condition(
        ctx_feats,
        ctx_T_tgt,
        K_ctx,
        tgt_T,
        K_tgt,
        encoder_res=gen.encoder_res,
        drone_res=gen.drone_res,
        tgt_patch=gen.patch,
        prev=prev,
        prev_T=prev_T,
        prev_noise=prev_noise,
    )


def measure_latency(
    gen: Generator,
    cond: GeneratorCondition,
    steps: int,
    device: torch.device,
    *,
    kind: SamplerKind = "meanflow",
    warmup: int = 10,
    iters: int = 50,
    sample_seed: int = 0,
) -> LatencyStats:
    """按 SPEC §7.5 计时规范测量单步数采样延迟与 CUDA 峰值显存（计时前后强制设备同步）。"""
    if steps < 1:
        raise ValueError(f"steps 必须为正整数：{steps}")
    if warmup < 0 or iters < 1:
        raise ValueError(f"warmup ({warmup}) 必须非负，iters ({iters}) 必须为正整数")

    gen.eval()
    sample_gen = torch.Generator().manual_seed(sample_seed)
    with torch.no_grad():
        for _ in range(warmup):
            sample_generator(gen, cond, steps=steps, kind=kind, generator=sample_gen)
        sync(device)

        reset_peak_memory(device)
        elapsed_ms: list[float] = []
        for _ in range(iters):
            sync(device)
            start = time.perf_counter()
            out = sample_generator(gen, cond, steps=steps, kind=kind, generator=sample_gen)
            sync(device)
            elapsed_ms.append((time.perf_counter() - start) * 1000.0)
        assert torch.isfinite(out).all(), "bench 采样输出出现非有限值"
        mem_mb = peak_memory_mb(device)

    arr = np.asarray(elapsed_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    std_ms = float(arr.std(ddof=0))
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    assert math.isfinite(mean_ms) and mean_ms > 0.0
    return LatencyStats(
        steps=steps,
        kind=kind,
        batch_size=int(cond.ctx_feats.shape[0]),
        warmup=warmup,
        iters=iters,
        mean_ms=round(mean_ms, 4),
        std_ms=round(std_ms, 4),
        p50_ms=round(p50_ms, 4),
        p95_ms=round(p95_ms, 4),
        fps=round(1000.0 / mean_ms, 2),
        peak_memory_mb=round(mem_mb, 2) if mem_mb is not None else None,
    )


def measure_encoder_latency(
    encoder: PatchEncoder,
    input_res: int,
    device: torch.device,
    *,
    num_cams: int = 4,
    warmup: int = 10,
    iters: int = 50,
) -> EncoderLatencyStats:
    """测量实时单步（4 路小车相机）编码器前向延迟与 CUDA 峰值显存。"""
    if num_cams < 1 or input_res < 1:
        raise ValueError(f"num_cams ({num_cams}) 与 input_res ({input_res}) 必须为正整数")
    if warmup < 0 or iters < 1:
        raise ValueError(f"warmup ({warmup}) 必须非负，iters ({iters}) 必须为正整数")
    if isinstance(encoder, torch.nn.Module):
        encoder.to(device)
        encoder.eval()

    rng = torch.Generator().manual_seed(0)
    rgb = torch.rand((num_cams, 3, input_res, input_res), generator=rng, dtype=torch.float32).to(device)
    with torch.no_grad():
        for _ in range(warmup):
            encoder.encode(rgb)
        sync(device)

        reset_peak_memory(device)
        elapsed_ms: list[float] = []
        for _ in range(iters):
            sync(device)
            start = time.perf_counter()
            tokens = encoder.encode(rgb)
            sync(device)
            elapsed_ms.append((time.perf_counter() - start) * 1000.0)
        assert torch.isfinite(tokens).all(), "编码器 bench 输出出现非有限值"
        mem_mb = peak_memory_mb(device)

    arr = np.asarray(elapsed_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    std_ms = float(arr.std(ddof=0))
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    assert math.isfinite(mean_ms) and mean_ms > 0.0
    return EncoderLatencyStats(
        encoder_id=encoder.encoder_id,
        num_cams=num_cams,
        input_res=input_res,
        warmup=warmup,
        iters=iters,
        mean_ms=round(mean_ms, 4),
        std_ms=round(std_ms, 4),
        p50_ms=round(p50_ms, 4),
        p95_ms=round(p95_ms, 4),
        fps=round(1000.0 / mean_ms, 2),
        peak_memory_mb=round(mem_mb, 2) if mem_mb is not None else None,
    )


def benchmark_latency(
    cfg: Config,
    *,
    checkpoint_path: str | Path | None = None,
    steps_list: Sequence[int] | None = None,
    kind: BenchKind = "auto",
    use_prev: bool | None = None,
    warmup: int | None = None,
    iters: int | None = None,
    use_ema: bool = True,
    include_encoder: bool = False,
    merge_lora: bool = False,
    encoder: PatchEncoder | None = None,
    out_dir: str | Path | None = None,
    device: torch.device | None = None,
) -> BenchReport:
    """运行 batch=1 的 1/2/4/50 步采样延迟与显存基准测试（可选含 4 路编码器端到端耗时）。"""
    target_steps = list(cfg.eval.steps if steps_list is None else steps_list)
    if not target_steps or any(s <= 0 for s in target_steps):
        raise ValueError(f"steps_list 必须为非空正整数序列：{target_steps}")
    n_warmup = cfg.eval.warmup if warmup is None else warmup
    n_iters = cfg.eval.iters if iters is None else iters
    target_device = device if device is not None else get_device()

    using_ema: bool | None = None
    ckpt_encoder: PatchEncoder | None = None
    if checkpoint_path is not None:
        bundle = load_checkpoint_bundle(
            checkpoint_path,
            use_ema=use_ema,
            device=target_device,
            encoder=encoder if isinstance(encoder, FrozenEncoder) else None,
            merge_lora=merge_lora,
        )
        stage, loaded_model, using_ema = bundle.stage, bundle.model, bundle.using_ema
        if not isinstance(loaded_model, Generator):
            raise ValueError(f"bench 仅支持 Generator checkpoint，收到 stage={stage!r}")
        model = loaded_model
        ckpt_encoder = bundle.encoder
        active_use_prev = model.use_prev if use_prev is None else use_prev
        if active_use_prev and not model.use_prev:
            raise ValueError("当前 checkpoint 未启用时间递归（use_prev=False），不能指定 use_prev=True")
        resolved_kind: SamplerKind = bundle.sampler_kind if kind == "auto" else kind
    else:
        if cfg.encoder.res % _ENCODER_PATCH_SIZE != 0:
            raise ValueError(f"encoder.res ({cfg.encoder.res}) 不能被 {_ENCODER_PATCH_SIZE} 整除")
        grid = cfg.encoder.res // _ENCODER_PATCH_SIZE
        if cfg.encoder.pool_2x2:
            if grid % 2 != 0:
                raise ValueError(f"pool_2x2 要求编码器 patch 网格 ({grid}) 为偶数")
            grid //= 2
        active_use_prev = cfg.train.meanflow_use_prev if use_prev is None else use_prev
        stage = "meanflow" if kind != "fm" else "fm"
        model = Generator(
            feat_dim=_DEFAULT_FEAT_DIM,
            num_ctx_patches=grid * grid,
            encoder_res=cfg.encoder.res,
            drone_res=cfg.sim.drone_res,
            patch=cfg.model.patch,
            dim=cfg.model.dim,
            depth=cfg.model.depth,
            heads=cfg.model.heads,
            p_drop=cfg.model.p_drop,
            use_prev=active_use_prev,
            hourglass_shallow=cfg.model.hourglass_shallow,
            num_ctx_steps=len(cfg.data.ctx_offsets),
        ).to(target_device)
        model.eval()
        resolved_kind = "meanflow" if kind == "auto" else kind

    encoder_stats: EncoderLatencyStats | None = None
    lora_merged = isinstance(ckpt_encoder, FrozenEncoder) and ckpt_encoder.lora_merged
    if include_encoder or encoder is not None:
        active_encoder: PatchEncoder = (
            encoder
            if encoder is not None
            else (
                ckpt_encoder if ckpt_encoder is not None else FrozenEncoder.from_config(cfg.encoder).to(target_device)
            )
        )
        lora_merged = isinstance(active_encoder, FrozenEncoder) and active_encoder.lora_merged
        encoder_stats = measure_encoder_latency(
            active_encoder,
            active_encoder.input_res,
            target_device,
            warmup=n_warmup,
            iters=n_iters,
        )

    cond = _make_synthetic_bench_condition(model, target_device, use_prev=active_use_prev)
    raw_results = [
        measure_latency(
            model,
            cond,
            step_count,
            target_device,
            kind=resolved_kind,
            warmup=n_warmup,
            iters=n_iters,
        )
        for step_count in target_steps
    ]
    results: list[LatencyStats] = []
    for item in raw_results:
        if encoder_stats is not None:
            e2e_ms = round(encoder_stats.mean_ms + item.mean_ms, 4)
            results.append(
                LatencyStats(
                    steps=item.steps,
                    kind=item.kind,
                    batch_size=item.batch_size,
                    warmup=item.warmup,
                    iters=item.iters,
                    mean_ms=item.mean_ms,
                    std_ms=item.std_ms,
                    p50_ms=item.p50_ms,
                    p95_ms=item.p95_ms,
                    fps=item.fps,
                    peak_memory_mb=item.peak_memory_mb,
                    end_to_end_ms=e2e_ms,
                    end_to_end_fps=round(1000.0 / e2e_ms, 2),
                )
            )
        else:
            results.append(item)
    report = BenchReport(
        platform=f"{sys.platform}-{platform.machine()}",
        device=str(target_device),
        device_name=device_name(target_device),
        torch_version=str(torch.__version__),
        rvz_version=importlib.metadata.version("reality-view-zero"),
        git_hash=_git_hash(),
        timestamp=datetime.now(UTC).isoformat(),
        checkpoint=str(Path(checkpoint_path)) if checkpoint_path is not None else None,
        stage=stage,
        use_ema=using_ema,
        model_meta=model.model_meta(),
        params=sum(param.numel() for param in model.parameters()),
        batch_size=1,
        warmup=n_warmup,
        iters=n_iters,
        results=results,
        encoder_stats=encoder_stats,
        lora_merged=lora_merged,
    )
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / f"bench_{sys.platform}.json").write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report
