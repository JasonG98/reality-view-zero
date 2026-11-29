"""rvz 命令行入口（ARCH §9）；只做参数解析与调度，不含业务逻辑。"""

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import tyro

# MuJoCo EGL 必须在 import mujoco 之前设置（ARCH §7），故入口先设环境再导入业务模块。
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from rvz.config import load_config  # 须晚于 MUJOCO_GL 设置（import 链会拉入 mujoco）
from rvz.data.dataset import SplitName
from rvz.data.features import cache_features, feature_cache_dir
from rvz.data.viz import viz_episode
from rvz.doctor import run_doctor  # 须晚于 MUJOCO_GL 设置
from rvz.evaluate.bench import BenchKind, BenchReport, benchmark_latency
from rvz.evaluate.metrics import (
    AblationMode,
    EvalReport,
    evaluate_checkpoint,
    evaluate_checkpoint_multi_steps,
    evaluate_copy_nearest_cam,
)
from rvz.evaluate.report import build_report, sample_checkpoint, sample_rollout_checkpoint
from rvz.evaluate.rollout import RolloutReport, evaluate_rollout
from rvz.models.encoder import FrozenEncoder
from rvz.sim.record import generate_many
from rvz.train.loop import StageName
from rvz.train.loop import run as run_train
from rvz.viewer import run_viewer, run_viewer_headless

_STATUS_ICON = {"pass": "✅", "fail": "❌", "skip": "⚠️"}
BaselineName = Literal["copy_nearest_cam"]


@dataclass(frozen=True)
class DoctorCommand:
    """M0 环境/可行性检查，写 runs/doctor_<platform>.json。

    Args:
        config: YAML 配置路径；缺省用内置默认值。
        overrides: 覆盖配置项。
        download: 启用需联网的检查（DINOv3 前向、lpips 权重下载）。
    """

    config: str | None = None
    overrides: Annotated[
        tyro.conf.UseAppendAction[list[str]],
        tyro.conf.arg(name="set", metavar="a.b.c=value"),
    ] = field(default_factory=list)
    download: bool = False


@dataclass(frozen=True)
class GenDataCommand:
    """生成 half-open seed 范围内的 episode。

    Args:
        seeds: 范围 a:b，例如 0:20 生成 seed 0 到 19。
        config: YAML 配置路径。
        out: 输出目录，缺省为 data.raw_dir。
        workers: 进程数，每个进程独立渲染器。
        overrides: 覆盖配置项。
    """

    seeds: str
    config: str | None = None
    out: str | None = None
    workers: int = 1
    overrides: Annotated[
        tyro.conf.UseAppendAction[list[str]],
        tyro.conf.arg(name="set", metavar="a.b.c=value"),
    ] = field(default_factory=list)


@dataclass(frozen=True)
class VizEpisodeCommand:
    """导出一个 episode 的上下文接触表与位姿重投影检查图。

    Args:
        episode: episode npz 路径。
        config: YAML 配置路径。
        out: 图片输出目录。
        step: 时刻下标。
        drone_index: 无人机下标。
        overrides: 覆盖配置项。
    """

    episode: str
    config: str | None = None
    out: str = "runs/viz/latest"
    step: int = 0
    drone_index: int = 0
    overrides: Annotated[
        tyro.conf.UseAppendAction[list[str]],
        tyro.conf.arg(name="set", metavar="a.b.c=value"),
    ] = field(default_factory=list)


@dataclass(frozen=True)
class ViewerCommand:
    """实时显示左侧小车四路相机、中间无人机真值与可选右侧实时滚动生成。

    Args:
        seed: 仓库布局与小车轨迹的非负随机种子。
        config: YAML 配置路径，默认使用 configs/viewer.yaml。
        drone_index: 无人机下标，从 0 开始。
        checkpoint: 可选模型 checkpoint；传入时开启三栏实时生成与交互调机位。
        steps: checkpoint 实时生成采样步数（1/2/4 等）。
        use_ema: 加载 checkpoint 时优先使用 EMA 权重。
        prev_noise: 滚动推理施加的上一步噪声强度，缺省使用 eval.prev_noise_infer。
        headless_steps: 无头连续压测步数（供自动化验收，不打开 Tk 窗口）。
        record_out: 无头压测输出目录（保存关键帧三栏对比 PNG 与报告 JSON）。
        overrides: 覆盖配置项。
    """

    seed: int = 0
    config: str = str(Path(__file__).with_name("viewer.yaml").resolve())
    drone_index: int = 0
    checkpoint: str | None = None
    steps: int = 4
    use_ema: bool = True
    prev_noise: float | None = None
    headless_steps: int | None = None
    record_out: str | None = None
    overrides: Annotated[
        tyro.conf.UseAppendAction[list[str]],
        tyro.conf.arg(name="set", metavar="a.b.c=value"),
    ] = field(default_factory=list)


@dataclass(frozen=True)
class CacheFeatsCommand:
    """离线提取并幂等缓存冻结编码器 patch 特征（写 manifest.json）。

    Args:
        config: YAML 配置路径。
        raw_dir: 原始 episode 目录，缺省为 data.raw_dir。
        out: 特征缓存目录，缺省为 data.feats_dir/{encoder}_{res}。
        seeds: 可选 half-open seed 范围 a:b，仅缓存子集。
        batch_size: 编码器批大小。
        overrides: 覆盖配置项。
    """

    config: str | None = None
    raw_dir: str | None = None
    out: str | None = None
    seeds: str | None = None
    batch_size: int = 32
    overrides: Annotated[
        tyro.conf.UseAppendAction[list[str]],
        tyro.conf.arg(name="set", metavar="a.b.c=value"),
    ] = field(default_factory=list)


@dataclass(frozen=True)
class TrainCommand:
    """统一训练入口（SPEC §6、§9）。

    Args:
        stage: 训练阶段（regress / fm / fm_rec / meanflow / lora）。
        run: 运行名或目录（单个名称自动写入 runs/<name>）。
        config: YAML 配置路径。
        resume: 从 <run_dir>/ckpt/latest.pt 恢复训练。
        init_from: 可选热启动源 checkpoint（如由 fm 热启动 fm_rec 或 meanflow，与 resume 互斥）。
        overfit_episode: 仅使用指定 seed 的单个 episode 训练。
        overrides: 覆盖配置项。
    """

    stage: StageName = "regress"
    run: str = "regress"
    config: str | None = None
    resume: bool = False
    init_from: str | None = None
    overfit_episode: int | None = None
    overrides: Annotated[
        tyro.conf.UseAppendAction[list[str]],
        tyro.conf.arg(name="set", metavar="a.b.c=value"),
    ] = field(default_factory=list)


@dataclass(frozen=True)
class SampleCommand:
    """用 checkpoint 对指定 episode/step/drone 采样并导出对比图（SPEC §9）。

    Args:
        checkpoint: checkpoint 路径。
        seed: episode 随机种子。
        step: 起始时刻下标（>= 1）。
        drone_index: 无人机下标（从 0 开始）。
        steps: fm / fm_rec 采样步数（默认 50）。
        rollout_steps: 滚动推理步数；1 为单步对比图，>1 导出多步滚动条带图。
        prev_noise: 滚动推理时对上一步预测施加的噪声强度，缺省用 eval.prev_noise_infer。
        out: 输出目录。
        use_ema: 优先使用 EMA 权重。
        sample_seed: 初始高斯噪声随机种子。
        config: YAML 配置路径。
        overrides: 覆盖配置项。
    """

    checkpoint: str
    seed: int
    step: int = 1
    drone_index: int = 0
    steps: int = 50
    rollout_steps: int = 1
    prev_noise: float | None = None
    out: str = "runs/samples/latest"
    use_ema: bool = True
    sample_seed: int = 0
    config: str | None = None
    overrides: Annotated[
        tyro.conf.UseAppendAction[list[str]],
        tyro.conf.arg(name="set", metavar="a.b.c=value"),
    ] = field(default_factory=list)


@dataclass(frozen=True)
class EvalCommand:
    """评估基线或 checkpoint，在指定划分上计算 LPIPS/PSNR/SSIM 或滚动漂移曲线。

    Args:
        config: YAML 配置路径。
        baseline: 非训练基线名称（与 checkpoint 二选一）。
        checkpoint: 待评估 checkpoint 路径（与 baseline 二选一）。
        split: 评估划分（默认 val）。
        seeds: 可选 half-open seed 范围 a:b，覆盖 split。
        out: 报告输出目录，缺省为 runs/eval_<name>。
        use_ema: 评估 checkpoint 时优先使用 EMA 权重。
        steps: 采样步数，支持单值（如 50）或逗号分隔多步（如 1,2,4,50，仅非 rollout 模式）。
        rollout: 若指定则运行 K 步滚动漂移评估（SPEC §7.4，例如 --rollout 10）。
        rollout_start: 滚动评估起始时刻下标（默认 1）。
        prev_noise: 滚动评估时对上一步预测施加的噪声强度，缺省用 eval.prev_noise_infer。
        buckets: 是否按 SPEC §7.3 输出四维分桶指标（距离/高度/角速度/弹簧臂与遮挡）。
        ablation: 评估期条件消融（none / no_pose / no_time / drop_1cam / drop_2cam）。
        drop_cams: 滚动评估时每步确定性屏蔽的小车相机数量（0/1/2）。
        drift_threshold: 可选滚动漂移比阈值覆盖（默认 1.3；M10 K=30 使用 1.25）。
        max_samples: 可选最大评估样本数（滚动模式下为最大轨迹数）。
        overrides: 覆盖配置项。
    """

    config: str | None = None
    baseline: BaselineName | None = None
    checkpoint: str | None = None
    split: SplitName = "val"
    seeds: str | None = None
    out: str | None = None
    use_ema: bool = True
    steps: str = "50"
    rollout: int | None = None
    rollout_start: int = 1
    prev_noise: float | None = None
    buckets: bool = False
    ablation: AblationMode = "none"
    drop_cams: int = 0
    drift_threshold: float | None = None
    max_samples: int | None = None
    overrides: Annotated[
        tyro.conf.UseAppendAction[list[str]],
        tyro.conf.arg(name="set", metavar="a.b.c=value"),
    ] = field(default_factory=list)


@dataclass(frozen=True)
class BenchCommand:
    """延迟与显存基准测试（SPEC §7.5：batch=1、warmup 10、iters 50、1/2/4/50 步）。

    Args:
        config: YAML 配置路径。
        checkpoint: 可选 Generator checkpoint；缺省按 config 构造同规模模型测速。
        steps: 逗号分隔采样步数（如 1,2,4,50）；缺省使用 eval.steps。
        kind: 采样器类型（auto / fm / meanflow）。
        use_prev: 可选覆盖是否启用时间递归条件（仅无 checkpoint 或兼容模型时有效）。
        warmup: 预热次数，缺省使用 eval.warmup（10）。
        iters: 正式计时次数，缺省使用 eval.iters（50）。
        use_ema: 加载 checkpoint 时优先使用 EMA 权重。
        include_encoder: 同步测量 4 路小车相机在线编码耗时并报告端到端延迟。
        merge_lora: 若 checkpoint 为 lora 阶段，推理前合并适配器权重以消除额外耗时。
        out: 报告输出目录，缺省为 runs/bench。
        overrides: 覆盖配置项。
    """

    config: str | None = None
    checkpoint: str | None = None
    steps: str | None = None
    kind: BenchKind = "auto"
    use_prev: bool | None = None
    warmup: int | None = None
    iters: int | None = None
    use_ema: bool = True
    include_encoder: bool = False
    merge_lora: bool = False
    out: str | None = None
    overrides: Annotated[
        tyro.conf.UseAppendAction[list[str]],
        tyro.conf.arg(name="set", metavar="a.b.c=value"),
    ] = field(default_factory=list)


@dataclass(frozen=True)
class ReportCommand:
    """汇总 M7 对比表、消融表、分桶表、漂移曲线、延迟表与定性对比图（SPEC §7.6）。

    Args:
        manifest: 汇总清单 JSON 路径。
        out: 综合报告输出目录。
        config: 可选 YAML 配置路径（保留统一 CLI 约定）。
        overrides: 覆盖配置项。
    """

    manifest: str
    out: str = "runs/v1_report"
    config: str | None = None
    overrides: Annotated[
        tyro.conf.UseAppendAction[list[str]],
        tyro.conf.arg(name="set", metavar="a.b.c=value"),
    ] = field(default_factory=list)


def _print_report(report: dict[str, object]) -> None:  # type: ignore[explicit-any]  # doctor 报告为异构 JSON 字典
    checks = report["checks"]
    assert isinstance(checks, list)
    for check in checks:
        assert isinstance(check, dict)
        icon = _STATUS_ICON[str(check["status"])]
        print(f"{icon} {check['name']}: {check['detail']}")
    print(f"\nG0 {'通过' if report['passed'] else '未通过'}（{report['platform']}，跳过项需另一平台或 --download）")
    print(f"报告：runs/doctor_{report['platform']}.json；门槛：runs/gates/G0_{report['platform']}.json")


def _print_eval_report(report: EvalReport, out_dir: Path) -> None:
    print(
        f"[{report.name}] split={report.split} n={report.num_samples} | "
        f"LPIPS={report.lpips.mean:.4f}±{report.lpips.std:.4f} | "
        f"PSNR={report.psnr.mean:.2f}±{report.psnr.std:.2f} dB | "
        f"SSIM={report.ssim.mean:.4f}±{report.ssim.std:.4f}"
    )
    print(f"报告：{out_dir / 'report.json'}")


def _print_rollout_report(report: RolloutReport, out_dir: Path) -> None:
    curve = " ".join(f"k{item.step_idx}={item.lpips.mean:.4f}" for item in report.per_step)
    flicker_part = (
        f" | flicker_l1={report.temporal_flicker_l1:.4f} ratio={report.temporal_flicker_ratio:.3f}"
        if report.temporal_flicker_l1 is not None and report.temporal_flicker_ratio is not None
        else ""
    )
    print(
        f"[{report.name} rollout K={report.rollout_steps} start={report.start_step}] "
        f"split={report.split} traj={report.num_trajectories} | "
        f"step1={report.step1_lpips:.4f} -> step{report.rollout_steps}={report.stepK_lpips:.4f} "
        f"(ratio={report.drift_ratio:.3f}, <= {report.drift_threshold:.1f}: {'✅' if report.drift_passed else '❌'}) | "
        f"mean LPIPS={report.overall_lpips.mean:.4f} "
        f"PSNR={report.overall_psnr.mean:.2f} dB SSIM={report.overall_ssim.mean:.4f}{flicker_part}"
    )
    print(f"LPIPS 曲线：{curve}")
    print(f"报告：{out_dir / 'rollout_report.json'}")


def _print_bench_report(report: BenchReport, out_dir: Path) -> None:
    print(
        f"[bench {report.stage}] {report.platform} | {report.device_name} ({report.device}) | "
        f"params={report.params:,} | batch={report.batch_size} warmup={report.warmup} iters={report.iters}"
    )
    if report.encoder_stats is not None:
        enc = report.encoder_stats
        enc_mem = f" | peak_mem={enc.peak_memory_mb:.1f} MiB" if enc.peak_memory_mb is not None else ""
        print(
            f"  encoder ({enc.num_cams}x{enc.input_res}): "
            f"{enc.mean_ms:.2f}±{enc.std_ms:.2f} ms (p50={enc.p50_ms:.2f}, p95={enc.p95_ms:.2f}) | "
            f"{enc.fps:.2f} fps{enc_mem}"
        )
    for item in report.results:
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
    command = tyro.extras.subcommand_cli_from_dict(
        {
            "doctor": DoctorCommand,
            "gen-data": GenDataCommand,
            "viz-episode": VizEpisodeCommand,
            "viewer": ViewerCommand,
            "cache-feats": CacheFeatsCommand,
            "train": TrainCommand,
            "sample": SampleCommand,
            "eval": EvalCommand,
            "bench": BenchCommand,
            "report": ReportCommand,
        },
        prog="rvz",
        description="reality-view-zero：多视角相机 → 无人机视角生成",
        args=argv,
    )
    cfg = load_config(command.config, command.overrides)
    if isinstance(command, DoctorCommand):
        report = run_doctor(cfg, download=command.download)
        _print_report(report)
        return 0 if report["passed"] else 1
    if isinstance(command, GenDataCommand):
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s：%(message)s")
        seeds = _parse_seed_range(command.seeds)
        out_dir = command.out or cfg.data.raw_dir
        generate_many(seeds, cfg.sim, out_dir, command.workers)
        print(f"已生成 {len(seeds)} 个 episode：{Path(out_dir)}")
        return 0
    if isinstance(command, ViewerCommand):
        if command.headless_steps is not None:
            if command.checkpoint is None:
                raise ValueError("--headless-steps 必须与 --checkpoint 联用")
            logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s：%(message)s")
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
        if command.checkpoint is None:
            run_viewer(command.seed, cfg.sim, drone_index=command.drone_index)
        else:
            run_viewer(
                command.seed,
                cfg.sim,
                drone_index=command.drone_index,
                checkpoint=command.checkpoint,
                full_cfg=cfg,
                sample_steps=command.steps,
                use_ema=command.use_ema,
                prev_noise_infer=command.prev_noise,
            )
        return 0
    if isinstance(command, CacheFeatsCommand):
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s：%(message)s")
        raw_dir = command.raw_dir or cfg.data.raw_dir
        out_dir = Path(command.out) if command.out else feature_cache_dir(cfg.data.feats_dir, cfg.encoder)
        seeds = _parse_seed_range(command.seeds) if command.seeds is not None else None
        encoder = FrozenEncoder.from_config(cfg.encoder)
        stats = cache_features(raw_dir, out_dir, encoder, cfg.encoder, seeds=seeds, batch_size=command.batch_size)
        print(f"特征缓存完成：{out_dir}（总计 {stats['total']}，新缓存 {stats['cached']}，跳过 {stats['skipped']}）")
        return 0
    if isinstance(command, TrainCommand):
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s：%(message)s")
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
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s：%(message)s")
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
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s：%(message)s")
        steps_list = _parse_steps_arg(command.steps) if command.steps is not None else None
        out_dir = Path(command.out) if command.out else Path("runs") / "bench"
        bench_kwargs: dict[str, object] = {}  # type: ignore[explicit-any]  # 保持默认调用签名兼容既有 CLI 单测
        if command.merge_lora:
            bench_kwargs["merge_lora"] = True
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
            **bench_kwargs,  # type: ignore[arg-type]
        )
        _print_bench_report(bench_report, out_dir)
        return 0
    if isinstance(command, ReportCommand):
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s：%(message)s")
        manifest_data = json.loads(Path(command.manifest).read_text(encoding="utf-8"))
        outputs = build_report(manifest_data, command.out)
        for name, path in outputs.items():
            print(f"{name}: {path}")
        return 0
    if isinstance(command, EvalCommand):
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s：%(message)s")
        if (command.baseline is None) == (command.checkpoint is None):
            raise ValueError("eval 必须且只能指定 --baseline 或 --checkpoint 之一")
        seeds = _parse_seed_range(command.seeds) if command.seeds is not None else None
        steps_list = _parse_steps_arg(command.steps)
        if command.rollout is not None:
            if command.checkpoint is None:
                raise ValueError("--rollout 仅支持与 --checkpoint 联用")
            if len(steps_list) != 1:
                raise ValueError("--rollout 仅支持单一采样步数 --steps N")
            out_dir = Path(command.out) if command.out else Path("runs") / f"rollout_{Path(command.checkpoint).stem}"
            rollout_kwargs: dict[str, object] = {}  # type: ignore[explicit-any]  # 保持默认调用签名兼容既有 CLI 单测
            if command.drift_threshold is not None:
                rollout_kwargs["drift_threshold"] = command.drift_threshold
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
                **rollout_kwargs,  # type: ignore[arg-type]
            )
            _print_rollout_report(rollout_report, out_dir)
            return 0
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
            _print_eval_report(eval_report, out_dir)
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
            _print_eval_report(eval_report, out_dir)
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
                print(
                    f"[{rep.name} steps={step_tag}] split={rep.split} n={rep.num_samples} | "
                    f"LPIPS={rep.lpips.mean:.4f}±{rep.lpips.std:.4f} | "
                    f"PSNR={rep.psnr.mean:.2f}±{rep.psnr.std:.2f} dB | "
                    f"SSIM={rep.ssim.mean:.4f}±{rep.ssim.std:.4f}"
                )
            print(f"汇总报告：{out_dir / 'report.json'}")
        return 0
    assert isinstance(command, VizEpisodeCommand)
    outputs = viz_episode(command.episode, command.out, step=command.step, drone_index=command.drone_index)
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
