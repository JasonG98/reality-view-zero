"""rvz 命令行入口（ARCH §9）：参数解析、延迟导入与子命令调度，不含业务逻辑。

帮助页按终端显示列宽排版，避免中文宽字符越过边框。
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import unicodedata
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal
from unittest.mock import patch

import tyro

# MuJoCo EGL 必须在 import mujoco 之前设置（ARCH §7），入口先设环境再按子命令延迟导入业务模块。
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from rvz.config import AblationMode, BenchKind, SplitName, StageName, load_config

_STATUS_ICON = {"pass": "✅", "fail": "❌", "skip": "⚠️"}
# 默认 viewer 配置路径；在此直接解析，避免为取常量而提前导入 viewer 子包（会拉入 torch）。
_DEFAULT_VIEWER_CONFIG = str((Path(__file__).parent / "viewer" / "viewer.yaml").resolve())
BaselineName = Literal["copy_nearest_cam"]
OverridesArg = Annotated[
    tyro.conf.UseAppendAction[list[str]],
    tyro.conf.arg(name="set", metavar="a.b.c=value"),
]


@dataclass(frozen=True)
class DoctorCommand:
    """环境与可行性检查，写 runs/doctor_<platform>.json。"""

    # YAML 配置路径；缺省用内置默认值。
    config: str | None = None
    # 覆盖配置项（可重复传入）。
    overrides: OverridesArg = field(default_factory=list)
    # 启用需联网的检查（DINOv3 前向、lpips 权重下载）。
    download: bool = False


@dataclass(frozen=True)
class GenDataCommand:
    """生成 half-open seed 范围内的 episode。"""

    # 范围 a:b，例如 0:20 生成 seed 0 到 19。
    seeds: str
    # YAML 配置路径。
    config: str | None = None
    # 输出目录，缺省为 data.raw_dir。
    out: str | None = None
    # 进程数，每个进程独立渲染器。
    workers: int = 1
    # 覆盖配置项（可重复传入）。
    overrides: OverridesArg = field(default_factory=list)


@dataclass(frozen=True)
class VizEpisodeCommand:
    """导出一个 episode 的上下文接触表与位姿重投影检查图。"""

    # episode npz 路径。
    episode: str
    # YAML 配置路径。
    config: str | None = None
    # 图片输出目录。
    out: str = "runs/viz/latest"
    # 时刻下标。
    step: int = 0
    # 无人机下标。
    drone_index: int = 0
    # 覆盖配置项（可重复传入）。
    overrides: OverridesArg = field(default_factory=list)


@dataclass(frozen=True)
class ViewerCommand:
    """实时显示左侧小车四路相机、中间无人机真值与可选右侧实时滚动生成。"""

    # 仓库布局与小车轨迹的非负随机种子。
    seed: int = 0
    # YAML 配置路径，默认使用 configs/viewer.yaml。
    config: str = _DEFAULT_VIEWER_CONFIG
    # 无人机下标，从 0 开始。
    drone_index: int = 0
    # 可选模型 checkpoint；传入时开启三栏实时生成与交互调机位。
    checkpoint: str | None = None
    # checkpoint 实时生成采样步数（1/2/4 等）。
    steps: int = 4
    # 加载 checkpoint 时优先使用 EMA 权重。
    use_ema: bool = True
    # 滚动推理施加的上一步噪声强度，缺省使用 eval.prev_noise_infer。
    prev_noise: float | None = None
    # 无头连续压测步数（供自动化验收，不打开 Tk 窗口）。
    headless_steps: int | None = None
    # 无头压测输出目录（保存关键帧三栏对比 PNG 与报告 JSON）。
    record_out: str | None = None
    # 启动基于 FastAPI + WebSocket 的浏览器端实时交互预览（适合远程/无头环境）。
    web: bool = False
    # Web Viewer 监听地址（默认 127.0.0.1，局域网访问可设 0.0.0.0）。
    host: str = "127.0.0.1"
    # Web Viewer 监听端口（默认 8765）。
    port: int = 8765
    # 覆盖配置项（可重复传入）。
    overrides: OverridesArg = field(default_factory=list)


@dataclass(frozen=True)
class CacheFeatsCommand:
    """离线提取并幂等缓存冻结编码器 patch 特征（写 manifest.json）。"""

    # YAML 配置路径。
    config: str | None = None
    # 原始 episode 目录，缺省为 data.raw_dir。
    raw_dir: str | None = None
    # 特征缓存目录，缺省为 data.feats_dir/{encoder}_{res}。
    out: str | None = None
    # 可选 half-open seed 范围 a:b，仅缓存子集。
    seeds: str | None = None
    # 编码器批大小。
    batch_size: int = 32
    # 覆盖配置项（可重复传入）。
    overrides: OverridesArg = field(default_factory=list)


@dataclass(frozen=True)
class TrainCommand:
    """统一训练入口，支持各训练阶段、断点恢复与热启动。"""

    # 训练阶段（regress / fm / fm_rec / meanflow / lora）。
    stage: StageName = "regress"
    # 运行名或目录（单个名称自动写入 runs/<name>）。
    run: str = "regress"
    # YAML 配置路径。
    config: str | None = None
    # 从 <run_dir>/ckpt/latest.pt 恢复训练。
    resume: bool = False
    # 可选热启动源 checkpoint（如由 fm 热启动 fm_rec 或 meanflow，与 resume 互斥）。
    init_from: str | None = None
    # 仅使用指定 seed 的单个 episode 训练。
    overfit_episode: int | None = None
    # 覆盖配置项（可重复传入）。
    overrides: OverridesArg = field(default_factory=list)


@dataclass(frozen=True)
class SampleCommand:
    """用 checkpoint 对指定 episode/step/drone 采样并导出对比图。"""

    # checkpoint 路径。
    checkpoint: str
    # episode 随机种子。
    seed: int
    # 起始时刻下标（>= 1）。
    step: int = 1
    # 无人机下标（从 0 开始）。
    drone_index: int = 0
    # fm / fm_rec 采样步数（默认 50）。
    steps: int = 50
    # 滚动推理步数；1 为单步对比图，>1 导出多步滚动条带图。
    rollout_steps: int = 1
    # 滚动推理时对上一步预测施加的噪声强度，缺省用 eval.prev_noise_infer。
    prev_noise: float | None = None
    # 输出目录。
    out: str = "runs/samples/latest"
    # 优先使用 EMA 权重。
    use_ema: bool = True
    # 初始高斯噪声随机种子。
    sample_seed: int = 0
    # YAML 配置路径。
    config: str | None = None
    # 覆盖配置项（可重复传入）。
    overrides: OverridesArg = field(default_factory=list)


@dataclass(frozen=True)
class EvalCommand:
    """评估基线或 checkpoint，在指定划分上计算 LPIPS/PSNR/SSIM 或滚动漂移曲线。"""

    # YAML 配置路径。
    config: str | None = None
    # 非训练基线名称（与 checkpoint 二选一）。
    baseline: BaselineName | None = None
    # 待评估 checkpoint 路径（与 baseline 二选一）。
    checkpoint: str | None = None
    # 评估划分（默认 val）。
    split: SplitName = "val"
    # 可选 half-open seed 范围 a:b，覆盖 split。
    seeds: str | None = None
    # 报告输出目录，缺省为 runs/eval_<name>。
    out: str | None = None
    # 评估 checkpoint 时优先使用 EMA 权重。
    use_ema: bool = True
    # 采样步数，支持单值（如 50）或逗号分隔多步（如 1,2,4,50，仅非 rollout 模式）。
    steps: str = "50"
    # 若指定则运行 K 步滚动漂移评估（例如 --rollout 10）。
    rollout: int | None = None
    # 滚动评估起始时刻下标（默认 1）。
    rollout_start: int = 1
    # 滚动评估时对上一步预测施加的噪声强度，缺省用 eval.prev_noise_infer。
    prev_noise: float | None = None
    # 是否输出四维分桶指标（距离/高度/角速度/弹簧臂与遮挡）。
    buckets: bool = False
    # 评估期条件消融（none / no_pose / no_time / drop_1cam / drop_2cam）。
    ablation: AblationMode = "none"
    # 滚动评估时每步确定性屏蔽的小车相机数量（0/1/2）。
    drop_cams: int = 0
    # 可选滚动漂移比阈值覆盖（默认 1.3）。
    drift_threshold: float | None = None
    # 可选最大评估样本数（滚动模式下为最大轨迹数）。
    max_samples: int | None = None
    # 覆盖配置项（可重复传入）。
    overrides: OverridesArg = field(default_factory=list)


@dataclass(frozen=True)
class BenchCommand:
    """延迟与显存基准测试（默认 batch=1、warmup 10、iters 50、1/2/4/50 步）。"""

    # YAML 配置路径。
    config: str | None = None
    # 可选 Generator checkpoint；缺省按 config 构造同规模模型测速。
    checkpoint: str | None = None
    # 逗号分隔采样步数（如 1,2,4,50）；缺省使用 eval.steps。
    steps: str | None = None
    # 采样器类型（auto / fm / meanflow）。
    kind: BenchKind = "auto"
    # 可选覆盖是否启用时间递归条件（仅无 checkpoint 或兼容模型时有效）。
    use_prev: bool | None = None
    # 预热次数，缺省使用 eval.warmup（10）。
    warmup: int | None = None
    # 正式计时次数，缺省使用 eval.iters（50）。
    iters: int | None = None
    # 加载 checkpoint 时优先使用 EMA 权重。
    use_ema: bool = True
    # 同步测量 4 路小车相机在线编码耗时并报告端到端延迟。
    include_encoder: bool = False
    # 若 checkpoint 为 lora 阶段，推理前合并适配器权重以消除额外耗时。
    merge_lora: bool = False
    # 报告输出目录，缺省为 runs/bench。
    out: str | None = None
    # 覆盖配置项（可重复传入）。
    overrides: OverridesArg = field(default_factory=list)


@dataclass(frozen=True)
class ReportCommand:
    """汇总对比表、消融表、分桶表、漂移曲线、延迟表与定性对比图。"""

    # 汇总清单 JSON 路径。
    manifest: str
    # 综合报告输出目录。
    out: str = "runs/v1_report"
    # 可选 YAML 配置路径（保留统一 CLI 约定）。
    config: str | None = None
    # 覆盖配置项（可重复传入）。
    overrides: OverridesArg = field(default_factory=list)


Command = (
    Annotated[DoctorCommand, tyro.conf.subcommand(name="doctor")]
    | Annotated[GenDataCommand, tyro.conf.subcommand(name="gen-data")]
    | Annotated[VizEpisodeCommand, tyro.conf.subcommand(name="viz-episode")]
    | Annotated[ViewerCommand, tyro.conf.subcommand(name="viewer")]
    | Annotated[CacheFeatsCommand, tyro.conf.subcommand(name="cache-feats")]
    | Annotated[TrainCommand, tyro.conf.subcommand(name="train")]
    | Annotated[SampleCommand, tyro.conf.subcommand(name="sample")]
    | Annotated[EvalCommand, tyro.conf.subcommand(name="eval")]
    | Annotated[BenchCommand, tyro.conf.subcommand(name="bench")]
    | Annotated[ReportCommand, tyro.conf.subcommand(name="report")]
)


@contextmanager
def _unicode_help() -> Generator[None]:
    """局部适配 tyro 1.0 的字符计数排版，解析结束或退出时恢复原渲染器。"""
    # tyro 暂无公开字宽回调；兼容逻辑只在本次解析期间生效。
    from tyro import _fmtlib

    original_render = _fmtlib._Text.render
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    padding = re.compile(r" +(?=(?:\x1b\[[0-9;]*m)*$)")

    def cell_width(text: str) -> int:
        return sum(
            0 if unicodedata.combining(char) else 2 if unicodedata.east_asian_width(char) in "WF" else 1
            for char in ansi.sub("", text)
        )

    def text_width(text: _fmtlib._Text) -> int:
        return cell_width(text.as_str_no_ansi())

    def render(text: _fmtlib._Text, width: int | None = None) -> list[str]:
        if width is None:
            return original_render(text)
        wrap_width = width
        while True:
            # 沿用 tyro 的分词与颜色，只收紧换行预算并按实际列宽补空格。
            lines = [padding.sub("", line) for line in original_render(text, wrap_width)]
            widths = [cell_width(line) for line in lines]
            overflow = max(widths, default=0) - width
            if overflow <= 0 or wrap_width <= 1:
                return [line + " " * max(0, width - cells) for line, cells in zip(lines, widths, strict=True)]
            wrap_width = max(1, wrap_width - (overflow + 1) // 2)

    with patch.object(_fmtlib._Text, "__len__", text_width), patch.object(_fmtlib._Text, "render", render):
        yield


@_unicode_help()
def parse_command(arguments: list[str] | None = None) -> Command:
    """解析命令行参数并返回对应的子命令配置对象。"""
    return tyro.cli(
        Command,
        args=arguments,
        prog="rvz",
        description="reality-view-zero：多视角相机 → 无人机视角生成",
    )


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s：%(message)s")


def _parse_steps_arg(text: str) -> list[int]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"steps 不能为空：{text!r}")
    parsed: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(f"steps 应为正整数或逗号分隔正整数列表：{text!r}") from exc
        if value <= 0:
            raise ValueError(f"steps 必须为正整数：{text!r}")
        if value not in parsed:
            parsed.append(value)
    return parsed


def _parse_seed_range(text: str) -> list[int]:
    try:
        start_text, stop_text = text.split(":")
        start, stop = int(start_text), int(stop_text)
    except ValueError as exc:
        raise ValueError(f"seeds 应为 half-open 范围 a:b：{text!r}") from exc
    if start < 0 or stop <= start:
        raise ValueError(f"seeds 应满足 0 <= a < b：{text!r}")
    return list(range(start, stop))


def _resolve_run_dir(run: str) -> Path:
    path = Path(run)
    if len(path.parts) == 1 and not path.is_absolute():
        return Path("runs") / path
    return path


def main(argv: list[str] | None = None) -> int:
    """解析并分发子命令，按命中分支延迟导入重型业务模块。"""
    command = parse_command(argv)
    cfg = load_config(command.config, command.overrides)

    if isinstance(command, DoctorCommand):
        from rvz.doctor import run_doctor

        report = run_doctor(cfg, download=command.download)
        checks = report["checks"]
        assert isinstance(checks, list)
        for check in checks:
            assert isinstance(check, dict)
            icon = _STATUS_ICON[str(check["status"])]
            print(f"{icon} {check['name']}: {check['detail']}")
        print(f"\nG0 {'通过' if report['passed'] else '未通过'}（{report['platform']}，跳过项需另一平台或 --download）")
        print(f"报告：runs/doctor_{report['platform']}.json；门槛：runs/gates/G0_{report['platform']}.json")
        return 0 if report["passed"] else 1

    if isinstance(command, GenDataCommand):
        _setup_logging()
        seeds = _parse_seed_range(command.seeds)
        out_dir = command.out or cfg.data.raw_dir
        from rvz.sim.record import generate_many

        generate_many(seeds, cfg.sim, out_dir, command.workers)
        print(f"已生成 {len(seeds)} 个 episode：{Path(out_dir)}")
        return 0

    if isinstance(command, ViewerCommand):
        if command.headless_steps is not None and command.web:
            raise ValueError("--headless-steps 与 --web 不能同时使用")
        if command.headless_steps is not None:
            if command.checkpoint is None:
                raise ValueError("--headless-steps 必须与 --checkpoint 联用")
            _setup_logging()
            from rvz.viewer import run_viewer_headless

            viewer_report = run_viewer_headless(
                command.seed,
                cfg,
                checkpoint_path=command.checkpoint,
                drone_index=command.drone_index,
                sample_steps=command.steps,
                num_steps=command.headless_steps,
                use_ema=command.use_ema,
                prev_noise_infer=command.prev_noise,
                record_out=command.record_out,
            )
            print(
                f"[viewer headless] steps={viewer_report['num_steps']} | "
                f"mean={viewer_report['mean_infer_ms']} ms ({viewer_report['fps']} fps) | "
                f"peak_cuda={viewer_report['peak_cuda_mb']} MiB | "
                f"rss={viewer_report['rss_early_mb']}->{viewer_report['rss_late_mb']} MiB"
            )
            return 0
        if command.web:
            _setup_logging()
            from rvz.viewer.web import run_web_viewer

            run_web_viewer(
                command.seed,
                cfg,
                drone_index=command.drone_index,
                checkpoint=command.checkpoint,
                sample_steps=command.steps,
                use_ema=command.use_ema,
                prev_noise_infer=command.prev_noise,
                host=command.host,
                port=command.port,
            )
            return 0
        from rvz.viewer.tk import run_viewer

        if command.checkpoint is None:
            run_viewer(command.seed, cfg, drone_index=command.drone_index)
        else:
            run_viewer(
                command.seed,
                cfg,
                drone_index=command.drone_index,
                checkpoint=command.checkpoint,
                sample_steps=command.steps,
                use_ema=command.use_ema,
                prev_noise_infer=command.prev_noise,
            )
        return 0

    if isinstance(command, CacheFeatsCommand):
        _setup_logging()
        seeds = _parse_seed_range(command.seeds) if command.seeds is not None else None
        from rvz.data.features import cache_features, feature_cache_dir
        from rvz.models.encoder import FrozenEncoder

        raw_dir = command.raw_dir or cfg.data.raw_dir
        out_dir = Path(command.out) if command.out else feature_cache_dir(cfg.data.feats_dir, cfg.encoder)
        encoder = FrozenEncoder.from_config(cfg.encoder)
        stats = cache_features(raw_dir, out_dir, encoder, cfg.encoder, seeds=seeds, batch_size=command.batch_size)
        print(f"特征缓存完成：{out_dir}（总计 {stats['total']}，新缓存 {stats['cached']}，跳过 {stats['skipped']}）")
        return 0

    if isinstance(command, TrainCommand):
        _setup_logging()
        from rvz.train.loop import run as run_train

        run_dir = _resolve_run_dir(command.run)
        ckpt_path = run_train(
            cfg,
            command.stage,
            run_dir,
            resume=command.resume,
            init_from=command.init_from,
            overfit_seed=command.overfit_episode,
        )
        print(f"训练完成：{ckpt_path}")
        return 0

    if isinstance(command, SampleCommand):
        _setup_logging()
        from rvz.evaluate.report import sample_checkpoint, sample_rollout_checkpoint

        if command.rollout_steps > 1:
            outputs = sample_rollout_checkpoint(
                command.checkpoint,
                cfg,
                seed=command.seed,
                start_step=command.step,
                drone_index=command.drone_index,
                rollout_steps=command.rollout_steps,
                steps=command.steps,
                prev_noise_infer=command.prev_noise,
                out_dir=command.out,
                use_ema=command.use_ema,
                sample_seed=command.sample_seed,
            )
        else:
            outputs = sample_checkpoint(
                command.checkpoint,
                cfg,
                seed=command.seed,
                step=command.step,
                drone_index=command.drone_index,
                steps=command.steps,
                out_dir=command.out,
                use_ema=command.use_ema,
                sample_seed=command.sample_seed,
            )
        for name, path in outputs.items():
            print(f"{name}: {path}")
        return 0

    if isinstance(command, BenchCommand):
        _setup_logging()
        steps_list = _parse_steps_arg(command.steps) if command.steps is not None else None
        out_dir = Path(command.out) if command.out else Path("runs") / "bench"
        from rvz.evaluate.bench import benchmark_latency

        bench_kwargs: dict[str, bool] = {"merge_lora": True} if command.merge_lora else {}
        bench_report = benchmark_latency(
            cfg,
            checkpoint_path=command.checkpoint,
            steps_list=steps_list,
            kind=command.kind,
            use_prev=command.use_prev,
            warmup=command.warmup,
            iters=command.iters,
            use_ema=command.use_ema,
            include_encoder=command.include_encoder,
            out_dir=out_dir,
            **bench_kwargs,
        )
        print(
            f"[bench {bench_report.stage}] {bench_report.platform} | "
            f"{bench_report.device_name} ({bench_report.device}) | "
            f"params={bench_report.params:,} | batch={bench_report.batch_size} "
            f"warmup={bench_report.warmup} iters={bench_report.iters}"
        )
        if bench_report.encoder_stats is not None:
            enc = bench_report.encoder_stats
            enc_mem = f" | peak_mem={enc.peak_memory_mb:.1f} MiB" if enc.peak_memory_mb is not None else ""
            print(
                f"  encoder ({enc.num_cams}x{enc.input_res}): "
                f"{enc.mean_ms:.2f}±{enc.std_ms:.2f} ms (p50={enc.p50_ms:.2f}, p95={enc.p95_ms:.2f}) | "
                f"{enc.fps:.2f} fps{enc_mem}"
            )
        for item in bench_report.results:
            mem_part = f" | peak_mem={item.peak_memory_mb:.1f} MiB" if item.peak_memory_mb is not None else ""
            e2e_part = (
                f" | e2e={item.end_to_end_ms:.2f} ms ({item.end_to_end_fps:.2f} fps)"
                if item.end_to_end_ms is not None and item.end_to_end_fps is not None
                else ""
            )
            print(
                f"  steps={item.steps:<2d} ({item.kind}): "
                f"{item.mean_ms:.2f}±{item.std_ms:.2f} ms (p50={item.p50_ms:.2f}, p95={item.p95_ms:.2f}) | "
                f"{item.fps:.2f} fps{mem_part}{e2e_part}"
            )
        print(f"报告：{out_dir / f'bench_{sys.platform}.json'}")
        return 0

    if isinstance(command, ReportCommand):
        _setup_logging()
        from rvz.evaluate.report import build_report

        manifest_data = json.loads(Path(command.manifest).read_text(encoding="utf-8"))
        outputs = build_report(manifest_data, command.out)
        for name, path in outputs.items():
            print(f"{name}: {path}")
        return 0

    if isinstance(command, EvalCommand):
        _setup_logging()
        if (command.baseline is None) == (command.checkpoint is None):
            raise ValueError("eval 必须且只能指定 --baseline 或 --checkpoint 之一")
        seeds = _parse_seed_range(command.seeds) if command.seeds is not None else None
        steps_list = _parse_steps_arg(command.steps)
        if command.rollout is not None:
            if command.checkpoint is None:
                raise ValueError("--rollout 仅支持与 --checkpoint 联用")
            if len(steps_list) != 1:
                raise ValueError("--rollout 仅支持单一采样步数 --steps N")
            from rvz.evaluate.rollout import evaluate_rollout

            out_dir = Path(command.out) if command.out else Path("runs") / f"rollout_{Path(command.checkpoint).stem}"
            rollout_kwargs: dict[str, float] = (
                {"drift_threshold": command.drift_threshold} if command.drift_threshold is not None else {}
            )
            rollout_report = evaluate_rollout(
                command.checkpoint,
                cfg,
                split=command.split,
                seeds=seeds,
                out_dir=out_dir,
                use_ema=command.use_ema,
                steps=steps_list[0],
                rollout_steps=command.rollout,
                start_step=command.rollout_start,
                prev_noise_infer=command.prev_noise,
                drop_cams=command.drop_cams,
                max_trajectories=command.max_samples,
                **rollout_kwargs,
            )
            curve = " ".join(f"k{item.step_idx}={item.lpips.mean:.4f}" for item in rollout_report.per_step)
            flicker_part = (
                f" | flicker_l1={rollout_report.temporal_flicker_l1:.4f} "
                f"ratio={rollout_report.temporal_flicker_ratio:.3f}"
                if rollout_report.temporal_flicker_l1 is not None and rollout_report.temporal_flicker_ratio is not None
                else ""
            )
            print(
                f"[{rollout_report.name} rollout K={rollout_report.rollout_steps} start={rollout_report.start_step}] "
                f"split={rollout_report.split} traj={rollout_report.num_trajectories} | "
                f"step1={rollout_report.step1_lpips:.4f} -> "
                f"step{rollout_report.rollout_steps}={rollout_report.stepK_lpips:.4f} "
                f"(ratio={rollout_report.drift_ratio:.3f}, <= {rollout_report.drift_threshold:.1f}: "
                f"{'✅' if rollout_report.drift_passed else '❌'}) | "
                f"mean LPIPS={rollout_report.overall_lpips.mean:.4f} "
                f"PSNR={rollout_report.overall_psnr.mean:.2f} dB "
                f"SSIM={rollout_report.overall_ssim.mean:.4f}{flicker_part}"
            )
            print(f"LPIPS 曲线：{curve}")
            print(f"报告：{out_dir / 'rollout_report.json'}")
            return 0

        from rvz.evaluate.metrics import (
            EvalReport,
            evaluate_checkpoint,
            evaluate_checkpoint_multi_steps,
            evaluate_copy_nearest_cam,
        )

        def print_eval_summary(rep: EvalReport, label: str) -> None:
            print(
                f"[{label}] split={rep.split} n={rep.num_samples} | "
                f"LPIPS={rep.lpips.mean:.4f}±{rep.lpips.std:.4f} | "
                f"PSNR={rep.psnr.mean:.2f}±{rep.psnr.std:.2f} dB | "
                f"SSIM={rep.ssim.mean:.4f}±{rep.ssim.std:.4f}"
            )

        if command.baseline is not None:
            out_dir = Path(command.out) if command.out else Path("runs") / f"eval_{command.baseline}"
            eval_report = evaluate_copy_nearest_cam(
                cfg,
                split=command.split,
                seeds=seeds,
                out_dir=out_dir,
                compute_buckets=command.buckets,
                max_samples=command.max_samples,
            )
            print_eval_summary(eval_report, eval_report.name)
            print(f"报告：{out_dir / 'report.json'}")
            return 0

        assert command.checkpoint is not None
        out_dir = Path(command.out) if command.out else Path("runs") / f"eval_{Path(command.checkpoint).stem}"
        if len(steps_list) == 1:
            eval_report = evaluate_checkpoint(
                command.checkpoint,
                cfg,
                split=command.split,
                seeds=seeds,
                out_dir=out_dir,
                use_ema=command.use_ema,
                steps=steps_list[0],
                ablation=command.ablation,
                compute_buckets=command.buckets,
                max_samples=command.max_samples,
            )
            print_eval_summary(eval_report, eval_report.name)
            print(f"报告：{out_dir / 'report.json'}")
        else:
            reports = evaluate_checkpoint_multi_steps(
                command.checkpoint,
                cfg,
                steps_list=steps_list,
                split=command.split,
                seeds=seeds,
                out_dir=out_dir,
                use_ema=command.use_ema,
                ablation=command.ablation,
                compute_buckets=command.buckets,
                max_samples=command.max_samples,
            )
            for rep in reports:
                step_tag = rep.sample_steps if rep.sample_steps is not None else 0
                print_eval_summary(rep, f"{rep.name} steps={step_tag}")
            print(f"汇总报告：{out_dir / 'report.json'}")
        return 0

    from rvz.data.viz import viz_episode

    outputs = viz_episode(command.episode, command.out, step=command.step, drone_index=command.drone_index)
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
