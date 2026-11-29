"""与 GUI 解耦的实时滚动推理会话、对比快照渲染与无头压测。"""

import json
import resource
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw

from rvz.config import Config
from rvz.data.features import PatchEncoder
from rvz.device import allocated_memory_mb, get_device, peak_memory_mb, reset_peak_memory, sync
from rvz.evaluate.metrics import LoadedCheckpoint, load_checkpoint_bundle, to_unit_range
from rvz.geometry import CAM_ORDER, relative, scale_K
from rvz.models.encoder import FrozenEncoder
from rvz.models.generator import Generator, add_prev_noise, build_condition
from rvz.models.sampler import sample as sample_generator
from rvz.sim.record import DronePoseOffset, InteractiveSimLoop, LiveFrame

_PANEL_GAP = 12


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


class LiveInferenceSession:
    """与前端 GUI 解耦的实时滚动生成会话，维护历史上下文与递归状态。"""

    def __init__(
        self,
        cfg: Config,
        checkpoint_path: str | Path,
        *,
        use_ema: bool = True,
        prev_noise_infer: float | None = None,
        sample_seed: int = 0,
        encoder: PatchEncoder | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = device if device is not None else get_device()
        self.prev_noise_infer = cfg.eval.prev_noise_infer if prev_noise_infer is None else prev_noise_infer
        self._sample_gen = torch.Generator().manual_seed(sample_seed)

        bundle: LoadedCheckpoint = load_checkpoint_bundle(
            checkpoint_path,
            use_ema=use_ema,
            device=self.device,
            encoder=encoder if isinstance(encoder, FrozenEncoder) else None,
            merge_lora=True,
        )
        if not isinstance(bundle.model, Generator):
            raise ValueError(f"viewer 仅支持 Generator checkpoint，收到 stage={bundle.stage!r}")
        self.bundle = bundle
        self.model: Generator = bundle.model
        self.model.eval()

        if encoder is not None:
            self.encoder: PatchEncoder = encoder
        elif bundle.encoder is not None:
            self.encoder = bundle.encoder
        else:
            self.encoder = FrozenEncoder.from_config(cfg.encoder).to(self.device)
        if isinstance(self.encoder, torch.nn.Module):
            self.encoder.to(self.device)
            self.encoder.eval()
        if self.encoder.input_res != self.model.encoder_res:
            raise ValueError(
                f"编码器分辨率 ({self.encoder.input_res}) 与模型 ({self.model.encoder_res}) 不匹配；"
                "请传入匹配的 --config"
            )

        ctx_offsets = list(cfg.data.ctx_offsets)
        if len(ctx_offsets) != self.model.num_ctx_steps:
            # 允许查看不同历史窗口时按 [-lag, ..., 0] 对齐模型实际槽位数。
            n_slots = self.model.num_ctx_steps
            ctx_offsets = list(range(-(n_slots - 1), 1))
        self.ctx_offsets = ctx_offsets
        self._max_history = abs(min(self.ctx_offsets)) + 1
        self._history: deque[tuple[torch.Tensor, np.ndarray]] = deque(maxlen=self._max_history)
        self._last_step: int | None = None
        self._prev_pred: torch.Tensor | None = None
        self._prev_T_W_C: np.ndarray | None = None

    def reset(self) -> None:
        self._history.clear()
        self._last_step = None
        self._prev_pred = None
        self._prev_T_W_C = None

    @torch.no_grad()
    def predict(self, frame: LiveFrame, *, sample_steps: int = 4) -> tuple[np.ndarray, float]:
        """根据当前仿真帧与滚动历史生成无人机视角图像 `(Hd, Wd, 3)` uint8 及耗时（ms）。"""
        if self._last_step is not None and frame.step == 0 and self._last_step > 0:
            self.reset()

        robot_tensor = (
            torch.from_numpy(frame.robot_rgb).permute(0, 3, 1, 2).to(device=self.device, dtype=torch.float32) / 255.0
        )
        t_start = perf_counter()
        feats_curr = self.encoder.encode(robot_tensor).detach()  # (4, N_ctx, C)

        is_paused_same_step = self._last_step == frame.step
        if not is_paused_same_step or not self._history:
            self._history.append((feats_curr, frame.T_W_B.copy()))
        else:
            # 暂停状态刷新当前帧特征，不覆盖历史滚动步。
            self._history[-1] = (feats_curr, frame.T_W_B.copy())

        hist_list = list(self._history)
        ctx_feats_list: list[torch.Tensor] = []
        ctx_T_list: list[np.ndarray] = []
        for offset in self.ctx_offsets:
            idx_from_end = len(hist_list) - 1 + offset
            hist_feats, hist_T_W_B = hist_list[max(0, idx_from_end)]
            T_Bt_Bsrc = relative(frame.T_W_B, hist_T_W_B)
            ctx_T_src = np.einsum("ij,cjk->cik", T_Bt_Bsrc, frame.T_B_Crobot).astype(np.float32)
            ctx_feats_list.append(hist_feats)
            ctx_T_list.append(ctx_T_src)

        ctx_feats = torch.stack(ctx_feats_list, dim=0).unsqueeze(0)  # (1, S, 4, N, C)
        ctx_T_tgt = torch.from_numpy(np.stack(ctx_T_list, axis=0)).unsqueeze(0).to(self.device)

        robot_h, robot_w = frame.robot_rgb.shape[1:3]
        sx_ctx = self.model.encoder_res / float(robot_w)
        sy_ctx = self.model.encoder_res / float(robot_h)
        K_ctx_np = np.stack([scale_K(frame.K_robot[c], sx_ctx, sy_ctx) for c in range(4)], axis=0).astype(np.float32)
        K_ctx = torch.from_numpy(K_ctx_np).unsqueeze(0).to(self.device)

        drone_h, drone_w = frame.drone_rgb.shape[:2]
        K_tgt_np = scale_K(
            frame.K_drone,
            self.model.drone_res / float(drone_w),
            self.model.drone_res / float(drone_h),
        ).astype(np.float32)
        K_tgt = torch.from_numpy(K_tgt_np).unsqueeze(0).to(self.device)
        tgt_T = torch.from_numpy(relative(frame.T_W_B, frame.T_W_Cdrone)).unsqueeze(0).to(self.device)

        prev_noisy: torch.Tensor | None = None
        prev_T_tensor: torch.Tensor | None = None
        prev_noise: torch.Tensor | None = None
        if self.model.use_prev and self._prev_pred is not None and self._prev_T_W_C is not None:
            noise_lvl = torch.full((1,), self.prev_noise_infer, device=self.device, dtype=torch.float32)
            prev_noisy = add_prev_noise(self._prev_pred, noise_lvl, generator=self._sample_gen)
            prev_T_np = relative(frame.T_W_B, self._prev_T_W_C)
            prev_T_tensor = torch.from_numpy(prev_T_np).unsqueeze(0).to(self.device)
            prev_noise = noise_lvl

        cond = build_condition(
            ctx_feats,
            ctx_T_tgt,
            K_ctx,
            tgt_T,
            K_tgt,
            encoder_res=self.model.encoder_res,
            drone_res=self.model.drone_res,
            tgt_patch=self.model.patch,
            prev=prev_noisy,
            prev_T=prev_T_tensor,
            prev_noise=prev_noise,
        )
        pred = sample_generator(
            self.model,
            cond,
            steps=sample_steps,
            kind=self.bundle.sampler_kind,
            generator=self._sample_gen,
        )
        sync(self.device)
        infer_ms = (perf_counter() - t_start) * 1000.0

        pred_detached = pred.detach().clone()
        if not is_paused_same_step or self._prev_pred is None:
            self._prev_pred = pred_detached
            self._prev_T_W_C = frame.T_W_Cdrone.copy()
        self._last_step = frame.step

        unit = to_unit_range(pred_detached[0])
        arr = (unit.cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        return arr, infer_ms


def robot_quadrant_grid(robot_rgb: np.ndarray, tile: int, background: tuple[int, int, int]) -> Image.Image:
    """把 4 路小车相机按 CAM_ORDER 拼成 2×2 四宫格并标注相机名，供各快照导出复用。"""
    grid = Image.new("RGB", (tile * 2, tile * 2), background)
    draw = ImageDraw.Draw(grid)
    for cam_idx, label in enumerate(CAM_ORDER):
        cam_img = Image.fromarray(robot_rgb[cam_idx]).resize((tile, tile), Image.Resampling.BILINEAR)
        x, y = (cam_idx % 2) * tile, (cam_idx // 2) * tile
        grid.paste(cam_img, (x, y))
        draw.text((x + 4, y + 4), label, fill="white", stroke_width=1, stroke_fill="black")
    return grid


def render_three_panel_snapshot(
    frame: LiveFrame,
    pred_rgb: np.ndarray,
    caption: str,
) -> Image.Image:
    """导出三栏对比快照：左侧小车四宫格 | 中间仿真无人机 | 右侧模型生成。"""
    panel = max(256, int(frame.drone_rgb.shape[0]), int(pred_rgb.shape[0]))
    left = robot_quadrant_grid(frame.robot_rgb, panel // 2, (17, 22, 27))

    gt_img = Image.fromarray(frame.drone_rgb).resize((panel, panel), Image.Resampling.BILINEAR)
    pred_img = Image.fromarray(pred_rgb).resize((panel, panel), Image.Resampling.NEAREST)

    header_h = 54
    canvas = Image.new("RGB", (panel * 3 + _PANEL_GAP * 2, panel + header_h), (20, 24, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), caption, fill=(235, 240, 248))
    canvas.paste(left, (0, header_h))
    canvas.paste(gt_img, (panel + _PANEL_GAP, header_h))
    canvas.paste(pred_img, ((panel + _PANEL_GAP) * 2, header_h))
    for idx, title in enumerate(("1. Robot 4-Cam", "2. GT Drone", "3. Live Pred")):
        draw.text((idx * (panel + _PANEL_GAP) + 8, 29), title, fill=(190, 215, 245))
    return canvas


def run_viewer_headless(
    seed: int,
    cfg: Config,
    *,
    checkpoint_path: str | Path,
    drone_index: int = 0,
    sample_steps: int = 4,
    num_steps: int = 200,
    use_ema: bool = True,
    prev_noise_infer: float | None = None,
    record_out: str | Path | None = None,
    encoder: PatchEncoder | None = None,
    device: torch.device | None = None,
) -> dict[str, object]:  # type: ignore[explicit-any]  # 汇总异构 JSON 指标字典
    """无头运行实时交互预览压测（含脚本化改机位、显存/内存监测与关键帧三栏对比导出）。"""
    if num_steps < 1:
        raise ValueError(f"num_steps 必须为正整数：{num_steps}")
    session = LiveInferenceSession(
        cfg,
        checkpoint_path,
        use_ema=use_ema,
        prev_noise_infer=prev_noise_infer,
        encoder=encoder,
        device=device,
    )
    reset_peak_memory(session.device)

    out_path = Path(record_out) if record_out is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    # 在中段注入距离、高度、俯仰与方位偏移，验证实时改机位立即可见。
    key_steps = {0, min(num_steps - 1, num_steps // 4), min(num_steps - 1, num_steps // 2), num_steps - 1}
    infer_times: list[float] = []
    cuda_alloc_series: list[float] = []
    rss_series: list[float] = []
    saved_frames: list[str] = []

    with InteractiveSimLoop(seed, cfg.sim, drone_index=drone_index) as sim_loop:
        for idx in range(num_steps):
            if idx < num_steps // 3:
                offset = DronePoseOffset()
            elif idx < (2 * num_steps) // 3:
                offset = DronePoseOffset(delta_distance=-0.35, delta_height=0.25, delta_elevation_deg=-8.0)
            else:
                offset = DronePoseOffset(delta_distance=0.25, delta_azimuth_deg=35.0, delta_elevation_deg=-5.0)
            frame = sim_loop.next_frame(offset=offset, advance=True)
            pred_rgb, infer_ms = session.predict(frame, sample_steps=sample_steps)
            infer_times.append(infer_ms)
            rss_series.append(_rss_mb())
            alloc_mb = allocated_memory_mb(session.device)
            if alloc_mb is not None:
                cuda_alloc_series.append(alloc_mb)

            if out_path is not None and idx in key_steps:
                caption = (
                    f"iter={idx} step={frame.step} | {sample_steps}s {infer_ms:.1f}ms | "
                    f"dist={frame.distance_m:.2f}m elev={frame.elevation_deg:.1f}deg az={frame.azimuth_deg:.1f}deg"
                )
                img_path = out_path / f"frame_{idx:04d}.png"
                render_three_panel_snapshot(frame, pred_rgb, caption).save(img_path)
                saved_frames.append(str(img_path))

    arr_ms = np.asarray(infer_times, dtype=np.float64)
    warmup_slice = arr_ms[min(5, len(arr_ms) - 1) :]
    peak_mb = peak_memory_mb(session.device)
    early_rss = rss_series[min(10, len(rss_series) - 1)]
    late_rss = rss_series[-1]
    report: dict[str, object] = {  # type: ignore[explicit-any]
        "seed": seed,
        "drone_index": drone_index,
        "num_steps": num_steps,
        "sample_steps": sample_steps,
        "checkpoint": str(checkpoint_path),
        "device": str(session.device),
        "mean_infer_ms": round(float(warmup_slice.mean()), 3),
        "p95_infer_ms": round(float(np.percentile(warmup_slice, 95)), 3),
        "fps": round(1000.0 / max(float(warmup_slice.mean()), 1e-6), 2),
        "peak_cuda_mb": round(peak_mb, 2) if peak_mb is not None else None,
        "cuda_alloc_early_mb": round(cuda_alloc_series[min(10, len(cuda_alloc_series) - 1)], 2)
        if cuda_alloc_series
        else None,
        "cuda_alloc_late_mb": round(cuda_alloc_series[-1], 2) if cuda_alloc_series else None,
        "rss_early_mb": round(early_rss, 2),
        "rss_late_mb": round(late_rss, 2),
        "saved_frames": saved_frames,
    }
    if out_path is not None:
        (out_path / "viewer_headless_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report
