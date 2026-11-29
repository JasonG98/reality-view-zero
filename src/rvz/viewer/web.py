"""基于 FastAPI + WebSocket 的实时仿真与在线滚动推理 Web Viewer 后端。"""

import asyncio
import io
import json
import logging
import math
import struct
import threading
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from rvz.config import Config, SimConfig
from rvz.geometry import CAM_ORDER
from rvz.sim.record import DronePoseOffset, InteractiveSimLoop, LiveFrame
from rvz.viewer.session import LiveInferenceSession, render_three_panel_snapshot, robot_quadrant_grid

logger = logging.getLogger(__name__)

_WEB_DIR = Path(__file__).with_name("static")
_CAMERA_LABELS = ("Front", "Left", "Right", "Rear")
_ROBOT_TILE_MAX_PX = 256
_JPEG_QUALITY = 85
_IDLE_WAIT_S = 0.1
_HEADER_STRUCT = struct.Struct(">I")
_DIFF_GAIN = 3.0

# 亮色界面下高对比度的 6 锚点伪彩色查找表（浅灰蓝 -> 靛蓝 -> 紫红 -> 橙红 -> 明黄）。
_HEATMAP_ANCHORS = np.asarray(
    [
        [244, 246, 250],
        [59, 130, 246],
        [124, 58, 237],
        [225, 29, 72],
        [249, 115, 22],
        [250, 204, 21],
    ],
    dtype=np.float32,
)


def _build_heatmap_lut() -> np.ndarray:
    positions = np.linspace(0.0, len(_HEATMAP_ANCHORS) - 1, 256, dtype=np.float32)
    low = np.floor(positions).astype(np.int32)
    high = np.minimum(low + 1, len(_HEATMAP_ANCHORS) - 1)
    weight = (positions - low)[:, None]
    lut = _HEATMAP_ANCHORS[low] * (1.0 - weight) + _HEATMAP_ANCHORS[high] * weight
    return np.clip(np.rint(lut), 0, 255).astype(np.uint8)


_HEATMAP_LUT = _build_heatmap_lut()


class SimLoopProtocol(Protocol):
    """Web Viewer 所需的最小仿真循环接口（便于单测注入合成帧）。"""

    def next_frame(self, offset: DronePoseOffset | None = None, *, advance: bool = True) -> LiveFrame: ...

    def close(self) -> None: ...


class SimLoopFactory(Protocol):
    """按 seed、配置和无人机下标构造仿真循环。"""

    def __call__(self, seed: int, sim_cfg: SimConfig, drone_index: int) -> SimLoopProtocol: ...


class InferenceSessionProtocol(Protocol):
    """Web Viewer 所需的最小在线推理会话接口。"""

    def reset(self) -> None: ...

    def predict(self, frame: LiveFrame, *, sample_steps: int = 4) -> tuple[np.ndarray, float]: ...


@dataclass
class ViewerControlState:
    """单全局会话的可变控制状态（须在锁内读写）。"""

    seed: int
    drone_index: int
    sample_steps: int
    paused: bool = False
    show_diff: bool = False
    delta_distance: float = 0.0
    delta_height: float = 0.0
    delta_elevation_deg: float = 0.0
    delta_azimuth_deg: float = 0.0


@dataclass(frozen=True)
class LatestSnapshot:
    """最近一帧无损原图，用于按需导出 PNG 快照。"""

    frame: LiveFrame
    pred_rgb: np.ndarray | None
    caption: str
    seed: int
    step: int


class ControlMessage(BaseModel):
    """前端通过 WebSocket 发送的控制指令。"""

    type: Literal[
        "adjust_pose",
        "set_pose",
        "set_paused",
        "toggle_pause",
        "step_once",
        "reset",
        "set_steps",
        "set_show_diff",
        "set_scene",
    ]
    d_dist: float | None = None
    d_height: float | None = None
    d_elev: float | None = None
    d_az: float | None = None
    paused: bool | None = None
    steps: int | None = Field(default=None, ge=1, le=100)
    show_diff: bool | None = None
    seed: int | None = Field(default=None, ge=0)
    drone_index: int | None = Field(default=None, ge=0)


def _default_sim_loop_factory(seed: int, sim_cfg: SimConfig, drone_index: int) -> SimLoopProtocol:
    return InteractiveSimLoop(seed, sim_cfg, drone_index=drone_index)


def _encode_jpeg(rgb: np.ndarray, *, quality: int = _JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def compose_robot_grid(robot_rgb: np.ndarray) -> np.ndarray:
    """将 4 路小车相机画面拼为 2×2 网格，用于浏览器端左侧面板显示。"""
    assert robot_rgb.ndim == 4 and robot_rgb.shape[0] == len(CAM_ORDER)
    raw_h, raw_w = int(robot_rgb.shape[1]), int(robot_rgb.shape[2])
    tile_h = min(raw_h, _ROBOT_TILE_MAX_PX)
    tile_w = min(raw_w, _ROBOT_TILE_MAX_PX)
    gap = 2
    canvas = Image.new("RGB", (tile_w * 2 + gap, tile_h * 2 + gap), (226, 232, 240))
    draw = ImageDraw.Draw(canvas)
    for idx, label in enumerate(_CAMERA_LABELS):
        img = Image.fromarray(robot_rgb[idx])
        if raw_h != tile_h or raw_w != tile_w:
            img = img.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        x = (idx % 2) * (tile_w + gap)
        y = (idx // 2) * (tile_h + gap)
        canvas.paste(img, (x, y))
        draw.rectangle((x + 5, y + 5, x + 52, y + 21), fill=(15, 23, 42))
        draw.text((x + 9, y + 7), label, fill=(248, 250, 252))
    return np.asarray(canvas, dtype=np.uint8)


def _align_gt_to_pred(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> np.ndarray:
    if gt_rgb.shape[:2] == pred_rgb.shape[:2]:
        return gt_rgb
    resized = Image.fromarray(gt_rgb).resize((pred_rgb.shape[1], pred_rgb.shape[0]), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _aligned_abs_diff(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> np.ndarray:
    """把 GT 对齐到预测尺寸后返回逐像素绝对差（float32，形状 `(H, W, 3)`）。"""
    aligned_gt = _align_gt_to_pred(gt_rgb, pred_rgb).astype(np.float32)
    return np.abs(aligned_gt - pred_rgb.astype(np.float32))


def _psnr_mae_from_diff(diff: np.ndarray) -> tuple[float, float]:
    mae = float(diff.mean())
    mse = float(np.mean(diff * diff))
    if mse <= 1e-10:
        return 99.9, 0.0
    return 10.0 * math.log10((255.0 * 255.0) / mse), mae


def _heatmap_from_diff(diff: np.ndarray) -> np.ndarray:
    scaled = np.clip(np.rint(diff.mean(axis=2) * _DIFF_GAIN), 0, 255).astype(np.uint8)
    return _HEATMAP_LUT[scaled]


def compute_psnr_mae(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> tuple[float, float]:
    """基于无损 uint8 原图计算 PSNR (dB) 与 MAE (0–255)。"""
    return _psnr_mae_from_diff(_aligned_abs_diff(gt_rgb, pred_rgb))


def render_diff_heatmap(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> np.ndarray:
    """将 GT 与生成图的逐像素 L1 误差映射为亮色界面友好的伪彩色热力图。"""
    return _heatmap_from_diff(_aligned_abs_diff(gt_rgb, pred_rgb))


def _render_two_panel_snapshot(frame: LiveFrame, caption: str) -> Image.Image:
    """无 checkpoint 模式导出两栏对比快照：左侧小车四宫格 | 右侧真值无人机。"""
    panel = max(256, int(frame.drone_rgb.shape[0]))
    gap = 12
    left = robot_quadrant_grid(frame.robot_rgb, panel // 2, (241, 245, 249))
    gt_img = Image.fromarray(frame.drone_rgb).resize((panel, panel), Image.Resampling.BILINEAR)
    header_h = 54
    canvas = Image.new("RGB", (panel * 2 + gap, panel + header_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), caption, fill=(15, 23, 42))
    canvas.paste(left, (0, header_h))
    canvas.paste(gt_img, (panel + gap, header_h))
    for idx, title in enumerate(("1. Robot 4-Cam", "2. GT Drone")):
        draw.text((idx * (panel + gap) + 8, 29), title, fill=(51, 65, 85))
    return canvas


def encode_snapshot_png(snapshot: LatestSnapshot) -> bytes:
    """将最近一帧无损编码为 PNG 快照字节流。"""
    if snapshot.pred_rgb is not None:
        img = render_three_panel_snapshot(snapshot.frame, snapshot.pred_rgb, snapshot.caption)
    else:
        img = _render_two_panel_snapshot(snapshot.frame, snapshot.caption)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def pack_binary_frame(header: dict[str, object], segments: list[tuple[str, bytes]]) -> bytes:  # type: ignore[explicit-any]  # 异构 JSON 元数据头
    """打包紧凑二进制帧：[4B header_len][JSON header][JPEG segments...]。"""
    header_with_images = dict(header)
    header_with_images["images"] = [{"name": name, "length": len(payload)} for name, payload in segments]
    header_bytes = json.dumps(header_with_images, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    parts = [_HEADER_STRUCT.pack(len(header_bytes)), header_bytes]
    parts.extend(payload for _, payload in segments)
    return b"".join(parts)


class WebViewerEngine:
    """单工作线程的全局仿真与推理引擎，保证 MuJoCo EGL 线程安全并在无客户端时自动挂起。"""

    def __init__(
        self,
        cfg: Config,
        *,
        seed: int = 0,
        drone_index: int = 0,
        sample_steps: int = 4,
        session: InferenceSessionProtocol | None = None,
        sim_loop_factory: SimLoopFactory = _default_sim_loop_factory,
    ) -> None:
        if seed < 0:
            raise ValueError(f"seed 必须为非负整数：{seed}")
        if drone_index < 0 or drone_index >= cfg.sim.n_drones:
            raise ValueError(f"drone_index={drone_index} 超出范围 [0, {cfg.sim.n_drones - 1}]")
        if sample_steps < 1:
            raise ValueError(f"sample_steps 必须为正整数：{sample_steps}")

        self.cfg = cfg
        self._session = session
        self._sim_loop_factory = sim_loop_factory
        self._state = ViewerControlState(seed=seed, drone_index=drone_index, sample_steps=sample_steps)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_requested = False
        self._pending_step_once = False
        self._dirty_render = True
        self._pending_reload: tuple[int, int] | None = None
        self._pending_reset = False
        self._last_error: str | None = None

        self._frame_seq = 0
        self._latest_packet: bytes | None = None
        self._latest_snapshot: LatestSnapshot | None = None
        self._latest_meta: dict[str, object] = {}  # type: ignore[explicit-any]  # 异构 JSON 状态快照

        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue[bytes]] = set()
        self._worker: threading.Thread | None = None

    def start(self, event_loop: asyncio.AbstractEventLoop) -> None:
        with self._cond:
            if self._worker is not None and self._worker.is_alive():
                return
            self._loop = event_loop
            self._stop_requested = False
            self._worker = threading.Thread(target=self._run_worker, name="rvz-web-viewer", daemon=True)
            self._worker.start()

    def stop(self) -> None:
        worker: threading.Thread | None
        with self._cond:
            self._stop_requested = True
            self._cond.notify_all()
            worker = self._worker
        if worker is not None:
            worker.join(timeout=5.0)

    def subscribe(self) -> tuple[asyncio.Queue[bytes], bytes | None]:
        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=1)
        with self._cond:
            self._subscribers.add(queue)
            cached = self._latest_packet
            if cached is None:
                self._dirty_render = True
            self._cond.notify_all()
        return queue, cached

    def unsubscribe(self, queue: asyncio.Queue[bytes]) -> None:
        with self._cond:
            self._subscribers.discard(queue)
            self._cond.notify_all()

    def active_client_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def get_state_dict(self) -> dict[str, object]:  # type: ignore[explicit-any]  # JSON API 返回
        with self._lock:
            if self._latest_meta:
                return dict(self._latest_meta)
            return {
                "seq": self._frame_seq,
                "step": 0,
                "seed": self._state.seed,
                "drone_index": self._state.drone_index,
                "n_drones": self.cfg.sim.n_drones,
                "has_pred": self._session is not None,
                "sample_steps": self._state.sample_steps,
                "paused": self._state.paused,
                "show_diff": self._state.show_diff,
                "active_clients": len(self._subscribers),
                "error": self._last_error,
                "offset": {
                    "d_dist": self._state.delta_distance,
                    "d_height": self._state.delta_height,
                    "d_elev": self._state.delta_elevation_deg,
                    "d_az": self._state.delta_azimuth_deg,
                },
            }

    def get_snapshot(self) -> LatestSnapshot | None:
        with self._lock:
            return self._latest_snapshot

    def apply_control(self, message: ControlMessage) -> None:
        with self._cond:
            self._last_error = None
            kind = message.type
            if kind == "adjust_pose":
                if message.d_dist is not None:
                    self._state.delta_distance = float(np.clip(self._state.delta_distance + message.d_dist, -2.5, 2.5))
                if message.d_height is not None:
                    self._state.delta_height = float(np.clip(self._state.delta_height + message.d_height, -1.5, 2.0))
                if message.d_elev is not None:
                    self._state.delta_elevation_deg = float(
                        np.clip(self._state.delta_elevation_deg + message.d_elev, -75.0, 60.0)
                    )
                if message.d_az is not None:
                    self._state.delta_azimuth_deg = float(self._state.delta_azimuth_deg + message.d_az)
                self._dirty_render = True
            elif kind == "set_pose":
                if message.d_dist is not None:
                    self._state.delta_distance = float(np.clip(message.d_dist, -2.5, 2.5))
                if message.d_height is not None:
                    self._state.delta_height = float(np.clip(message.d_height, -1.5, 2.0))
                if message.d_elev is not None:
                    self._state.delta_elevation_deg = float(np.clip(message.d_elev, -75.0, 60.0))
                if message.d_az is not None:
                    self._state.delta_azimuth_deg = float(np.clip(message.d_az, -180.0, 180.0))
                self._dirty_render = True
            elif kind == "set_paused" and message.paused is not None:
                self._state.paused = message.paused
                self._dirty_render = True
            elif kind == "toggle_pause":
                self._state.paused = not self._state.paused
                self._dirty_render = True
            elif kind == "step_once":
                self._state.paused = True
                self._pending_step_once = True
            elif kind == "reset":
                self._state.delta_distance = 0.0
                self._state.delta_height = 0.0
                self._state.delta_elevation_deg = 0.0
                self._state.delta_azimuth_deg = 0.0
                self._pending_reset = True
                self._dirty_render = True
            elif kind == "set_steps" and message.steps is not None:
                self._state.sample_steps = message.steps
                self._dirty_render = True
            elif kind == "set_show_diff" and message.show_diff is not None:
                self._state.show_diff = message.show_diff
                self._dirty_render = True
            elif kind == "set_scene":
                target_seed = self._state.seed if message.seed is None else message.seed
                target_drone = self._state.drone_index if message.drone_index is None else message.drone_index
                if target_drone >= self.cfg.sim.n_drones:
                    self._last_error = f"机位编号超出范围（有效范围 0–{self.cfg.sim.n_drones - 1}）"
                    self._dirty_render = True
                elif target_seed != self._state.seed or target_drone != self._state.drone_index:
                    self._pending_reload = (target_seed, target_drone)
                    self._dirty_render = True
            self._cond.notify_all()

    def _publish_packet(self, packet: bytes) -> None:
        with self._lock:
            loop = self._loop
            subscribers = tuple(self._subscribers)
        if loop is None or not subscribers:
            return

        def _deliver() -> None:
            for queue in subscribers:
                if queue.full():
                    with suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                with suppress(asyncio.QueueFull):
                    queue.put_nowait(packet)

        with suppress(RuntimeError):
            loop.call_soon_threadsafe(_deliver)

    def _run_worker(self) -> None:
        sim_loop: SimLoopProtocol | None = None
        try:
            while True:
                with self._cond:
                    while not self._stop_requested and (
                        not self._subscribers
                        or (
                            self._state.paused
                            and not self._pending_step_once
                            and not self._dirty_render
                            and self._pending_reload is None
                            and not self._pending_reset
                        )
                    ):
                        self._cond.wait(timeout=_IDLE_WAIT_S)
                    if self._stop_requested:
                        break

                    reload_req = self._pending_reload
                    self._pending_reload = None
                    reset_req = self._pending_reset
                    self._pending_reset = False
                    step_once = self._pending_step_once
                    self._pending_step_once = False
                    self._dirty_render = False

                    seed = self._state.seed
                    drone_index = self._state.drone_index
                    sample_steps = self._state.sample_steps
                    paused = self._state.paused
                    show_diff = self._state.show_diff
                    offset = DronePoseOffset(
                        delta_distance=self._state.delta_distance,
                        delta_height=self._state.delta_height,
                        delta_elevation_deg=self._state.delta_elevation_deg,
                        delta_azimuth_deg=self._state.delta_azimuth_deg,
                    )
                    error_msg = self._last_error

                started = perf_counter()

                if sim_loop is None or reload_req is not None:
                    target_seed, target_drone = reload_req if reload_req is not None else (seed, drone_index)
                    try:
                        new_loop = self._sim_loop_factory(target_seed, self.cfg.sim, target_drone)
                    except Exception as exc:
                        logger.warning("切换场景 seed=%d drone=%d 失败：%s", target_seed, target_drone, exc)
                        error_msg = f"无法加载 seed={target_seed} / drone={target_drone}：{exc}"
                        with self._lock:
                            self._last_error = error_msg
                        if sim_loop is None:
                            with self._cond:
                                self._cond.wait(timeout=0.5)
                            continue
                    else:
                        if sim_loop is not None:
                            sim_loop.close()
                        sim_loop = new_loop
                        seed, drone_index = target_seed, target_drone
                        if self._session is not None:
                            self._session.reset()
                        with self._lock:
                            self._state.seed = seed
                            self._state.drone_index = drone_index
                            self._last_error = None
                        error_msg = None

                if reset_req and self._session is not None:
                    self._session.reset()

                advance = (not paused) or step_once
                frame = sim_loop.next_frame(offset=offset, advance=advance)

                pred_rgb: np.ndarray | None = None
                infer_ms: float | None = None
                psnr_db: float | None = None
                mae: float | None = None
                diff: np.ndarray | None = None
                if self._session is not None:
                    pred_rgb, infer_ms = self._session.predict(frame, sample_steps=sample_steps)
                    diff = _aligned_abs_diff(frame.drone_rgb, pred_rgb)
                    psnr_db, mae = _psnr_mae_from_diff(diff)

                total_ms = (perf_counter() - started) * 1000.0
                fps = 1000.0 / max(infer_ms if infer_ms is not None else total_ms, 1e-3)

                robot_grid = compose_robot_grid(frame.robot_rgb)
                segments: list[tuple[str, bytes]] = [
                    ("robot", _encode_jpeg(robot_grid)),
                    ("gt", _encode_jpeg(frame.drone_rgb)),
                ]
                if pred_rgb is not None:
                    segments.append(("pred", _encode_jpeg(pred_rgb)))
                    if show_diff and diff is not None:
                        segments.append(("diff", _encode_jpeg(_heatmap_from_diff(diff))))

                with self._lock:
                    self._frame_seq += 1
                    seq = self._frame_seq
                    clients = len(self._subscribers)

                header: dict[str, object] = {  # type: ignore[explicit-any]
                    "seq": seq,
                    "step": frame.step,
                    "seed": seed,
                    "drone_index": drone_index,
                    "n_drones": self.cfg.sim.n_drones,
                    "has_pred": self._session is not None,
                    "sample_steps": sample_steps,
                    "paused": paused,
                    "show_diff": show_diff,
                    "infer_ms": round(infer_ms, 2) if infer_ms is not None else None,
                    "frame_ms": round(total_ms, 2),
                    "fps": round(fps, 1),
                    "psnr_db": round(psnr_db, 2) if psnr_db is not None else None,
                    "mae": round(mae, 2) if mae is not None else None,
                    "distance_m": round(frame.distance_m, 2),
                    "elevation_deg": round(frame.elevation_deg, 1),
                    "azimuth_deg": round(frame.azimuth_deg, 1),
                    "active_clients": clients,
                    "error": error_msg,
                    "offset": {
                        "d_dist": round(offset.delta_distance, 3),
                        "d_height": round(offset.delta_height, 3),
                        "d_elev": round(offset.delta_elevation_deg, 2),
                        "d_az": round(offset.delta_azimuth_deg, 2),
                    },
                }
                packet = pack_binary_frame(header, segments)

                caption_parts = [f"seed={seed}", f"drone={drone_index}", f"step={frame.step}"]
                if infer_ms is not None and psnr_db is not None:
                    caption_parts.append(f"{sample_steps}s {infer_ms:.1f}ms PSNR={psnr_db:.2f}dB")
                caption_parts.append(
                    f"dist={frame.distance_m:.2f}m elev={frame.elevation_deg:.1f}deg az={frame.azimuth_deg:.1f}deg"
                )
                snapshot = LatestSnapshot(
                    frame=frame,
                    pred_rgb=pred_rgb,
                    caption=" | ".join(caption_parts),
                    seed=seed,
                    step=frame.step,
                )

                with self._lock:
                    self._latest_packet = packet
                    self._latest_snapshot = snapshot
                    self._latest_meta = header

                self._publish_packet(packet)

                if not paused:
                    remaining = self.cfg.sim.dt - (perf_counter() - started)
                    if remaining > 0.001:
                        with self._cond:
                            if (
                                not self._stop_requested
                                and not self._dirty_render
                                and self._pending_reload is None
                                and not self._pending_reset
                            ):
                                self._cond.wait(timeout=remaining)
        finally:
            if sim_loop is not None:
                sim_loop.close()


def create_web_viewer_app(engine: WebViewerEngine) -> FastAPI:
    """构建 FastAPI 应用（主页、静态资源、状态与无损快照 API、WebSocket 流）。"""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        engine.start(asyncio.get_running_loop())
        try:
            yield
        finally:
            engine.stop()

    app = FastAPI(title="rvz Web Viewer", lifespan=lifespan)
    if _WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_WEB_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(_WEB_DIR / "index.html")

    @app.get("/api/state")
    async def api_state() -> dict[str, object]:  # type: ignore[explicit-any]  # JSON 端点
        return engine.get_state_dict()

    @app.get("/api/snapshot.png")
    async def api_snapshot() -> Response:
        snapshot = engine.get_snapshot()
        if snapshot is None:
            raise HTTPException(status_code=503, detail="尚未生成画面，请稍后重试")
        png_bytes = encode_snapshot_png(snapshot)
        filename = f"rvz_seed{snapshot.seed}_step{snapshot.step:04d}.png"
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.websocket("/ws")
    async def websocket_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        queue, cached = engine.subscribe()

        async def sender() -> None:
            if cached is not None:
                await websocket.send_bytes(cached)
            while True:
                packet = await queue.get()
                await websocket.send_bytes(packet)

        async def receiver() -> None:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    msg = ControlMessage.model_validate_json(raw_text)
                except Exception as exc:
                    logger.debug("忽略非法 WebSocket 控制消息：%s", exc)
                    continue
                engine.apply_control(msg)

        send_task = asyncio.create_task(sender())
        recv_task = asyncio.create_task(receiver())
        try:
            done, pending = await asyncio.wait({send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                    raise exc
        except WebSocketDisconnect:
            pass
        finally:
            engine.unsubscribe(queue)

    return app


def run_web_viewer(
    seed: int,
    cfg: Config,
    *,
    drone_index: int = 0,
    checkpoint: str | Path | None = None,
    sample_steps: int = 4,
    use_ema: bool = True,
    prev_noise_infer: float | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """启动实时 Web Viewer 服务（可选加载 checkpoint 进行在线滚动生成）。"""
    session: LiveInferenceSession | None = None
    if checkpoint is not None:
        session = LiveInferenceSession(
            cfg,
            checkpoint,
            use_ema=use_ema,
            prev_noise_infer=prev_noise_infer,
        )
    engine = WebViewerEngine(
        cfg,
        seed=seed,
        drone_index=drone_index,
        sample_steps=sample_steps,
        session=session,
    )
    app = create_web_viewer_app(engine)
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    print(f"rvz Web Viewer 已启动：http://{display_host}:{port}/  （按 Ctrl+C 停止）")
    uvicorn.run(app, host=host, port=port, log_level="warning")
