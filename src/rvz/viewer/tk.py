"""基于 Tkinter 的实时桌面预览窗口。"""

from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from rvz.config import Config
from rvz.geometry import CAM_ORDER
from rvz.sim.record import DronePoseOffset, InteractiveSimLoop
from rvz.viewer.session import LiveInferenceSession

# 精简版 Python 可能不含 Tk，其他 CLI 子命令仍需能导入。
try:
    import tkinter

    from PIL import ImageTk
except ImportError as error:
    if error.name not in {"tkinter", "_tkinter"}:
        raise
    tkinter = None

_CAMERA_LABELS = ("前视", "左视", "右视", "后视")  # 与 CAM_ORDER 对齐
_PANEL_GAP = 12
_TILE_GAP = 4
_LABEL_INSET = 8
_STATUS_BAR_H = 34
_LAYOUT_RETRY_MS = 10
_SCREEN_MARGIN = 80
_DEFAULT_WINDOW_WIDTH = 1060
_DEFAULT_WINDOW_HEIGHT = 536


def run_viewer(
    seed: int,
    cfg: Config,
    drone_index: int = 0,
    *,
    checkpoint: str | Path | None = None,
    sample_steps: int = 4,
    use_ema: bool = True,
    prev_noise_infer: float | None = None,
) -> None:
    """按仿真步长刷新桌面窗口（可选接入 checkpoint 实时三栏对比与交互调机位）。"""
    if tkinter is None:
        raise RuntimeError("当前 Python 缺少 Tk 支持，无法打开实时预览窗口")
    try:
        window = tkinter.Tk()
    except tkinter.TclError as error:
        raise RuntimeError("无法打开实时预览窗口，请在图形桌面会话中运行") from error

    session: LiveInferenceSession | None = None
    if checkpoint is not None:
        session = LiveInferenceSession(
            cfg,
            checkpoint,
            use_ema=use_ema,
            prev_noise_infer=prev_noise_infer,
        )

    has_pred = session is not None
    n_main_cols = 3 if has_pred else 2
    try:
        title_suffix = f" · 生成({sample_steps}步)" if has_pred else ""
        window.title(f"rvz 实时预览 · seed {seed}{title_suffix}")
        base_w = n_main_cols * max(cfg.sim.drone_res, 384) + (n_main_cols + 1) * _PANEL_GAP
        window_width = min(max(_DEFAULT_WINDOW_WIDTH, base_w), window.winfo_screenwidth() - _SCREEN_MARGIN)
        window_height = min(
            max(_DEFAULT_WINDOW_HEIGHT, cfg.sim.drone_res + 2 * _PANEL_GAP + (_STATUS_BAR_H if has_pred else 0)),
            window.winfo_screenheight() - _SCREEN_MARGIN,
        )
        window.geometry(f"{window_width}x{window_height}")
        window.minsize(640 if has_pred else 480, 280)
        window.protocol("WM_DELETE_WINDOW", window.quit)
        window.bind("<Escape>", lambda _event: window.quit())
        canvas = tkinter.Canvas(window, background="#11161b", highlightthickness=0)
        canvas.pack(fill="both", expand=True)

        camera_labels = (
            (*_CAMERA_LABELS, "无人机仿真视角", "模型生成视角") if has_pred else (*_CAMERA_LABELS, "无人机视角")
        )
        image_items = [canvas.create_image(0, 0, anchor="nw") for _ in camera_labels]
        label_items = [
            canvas.create_window(
                0,
                0,
                anchor="nw",
                window=tkinter.Label(canvas, text=label, background="#11161b", foreground="#f5f7fa", padx=8, pady=3),
            )
            for label in camera_labels
        ]
        status_var = tkinter.StringVar(value="")
        status_item = (
            canvas.create_window(
                0,
                0,
                anchor="nw",
                window=tkinter.Label(
                    canvas,
                    textvariable=status_var,
                    background="#182028",
                    foreground="#cfe2ff",
                    padx=10,
                    pady=4,
                ),
            )
            if has_pred
            else None
        )

        # 交互状态：鼠标左键拖动旋转方位/俯仰，滚轮与键盘调整距离/高度/步数。
        state: dict[str, float | int | bool | None] = {
            "d_dist": 0.0,
            "d_height": 0.0,
            "d_elev": 0.0,
            "d_az": 0.0,
            "paused": False,
            "steps": sample_steps,
            "drag_x": None,
            "drag_y": None,
        }

        def _reset_pose(_evt: object = None) -> None:
            state["d_dist"] = 0.0
            state["d_height"] = 0.0
            state["d_elev"] = 0.0
            state["d_az"] = 0.0
            if session is not None:
                session.reset()

        def _toggle_pause(_evt: object = None) -> None:
            state["paused"] = not bool(state["paused"])

        def _adjust(key: str, delta: float) -> None:
            state[key] = float(state[key] or 0.0) + delta

        def _on_press(evt: tkinter.Event) -> None:
            state["drag_x"], state["drag_y"] = evt.x, evt.y

        def _on_drag(evt: tkinter.Event) -> None:
            if state["drag_x"] is None or state["drag_y"] is None:
                return
            dx = evt.x - int(state["drag_x"])
            dy = evt.y - int(state["drag_y"])
            state["drag_x"], state["drag_y"] = evt.x, evt.y
            _adjust("d_az", -dx * 0.45)
            _adjust("d_elev", -dy * 0.35)

        def _on_wheel(evt: tkinter.Event) -> None:
            delta = -0.15 if getattr(evt, "delta", 0) > 0 or getattr(evt, "num", 0) == 4 else 0.15
            _adjust("d_dist", delta)

        window.bind("<space>", _toggle_pause)
        window.bind("r", _reset_pose)
        window.bind("R", _reset_pose)
        window.bind("w", lambda _e: _adjust("d_dist", -0.15))
        window.bind("s", lambda _e: _adjust("d_dist", 0.15))
        window.bind("q", lambda _e: _adjust("d_height", 0.10))
        window.bind("e", lambda _e: _adjust("d_height", -0.10))
        window.bind("<plus>", lambda _e: _adjust("d_dist", -0.15))
        window.bind("<minus>", lambda _e: _adjust("d_dist", 0.15))
        window.bind("<Left>", lambda _e: _adjust("d_az", -6.0))
        window.bind("<Right>", lambda _e: _adjust("d_az", 6.0))
        window.bind("<Up>", lambda _e: _adjust("d_elev", 4.0))
        window.bind("<Down>", lambda _e: _adjust("d_elev", -4.0))
        for step_choice in (1, 2, 4):
            window.bind(str(step_choice), lambda _e, s=step_choice: state.__setitem__("steps", s))
        canvas.bind("<ButtonPress-1>", _on_press)
        canvas.bind("<B1-Motion>", _on_drag)
        canvas.bind("<MouseWheel>", _on_wheel)
        canvas.bind("<Button-4>", _on_wheel)
        canvas.bind("<Button-5>", _on_wheel)

        frame_error: Exception | KeyboardInterrupt | None = None
        photos: list[ImageTk.PhotoImage] = []
        with InteractiveSimLoop(seed, cfg.sim, drone_index=drone_index) as sim_loop:

            def draw_frame() -> None:
                nonlocal frame_error, next_draw
                started = perf_counter()
                try:
                    width, height = canvas.winfo_width(), canvas.winfo_height()
                    usable_h = height - (_STATUS_BAR_H if has_pred else 0)
                    tile_size = min(
                        (width - (n_main_cols + 1) * _PANEL_GAP - 2 * _TILE_GAP) // (2 * n_main_cols),
                        (usable_h - 2 * _PANEL_GAP - _TILE_GAP) // 2,
                    )
                    if tile_size < 1:
                        next_draw = window.after(_LAYOUT_RETRY_MS, draw_frame)
                        return
                    offset = DronePoseOffset(
                        delta_distance=float(state["d_dist"] or 0.0),
                        delta_height=float(state["d_height"] or 0.0),
                        delta_elevation_deg=float(state["d_elev"] or 0.0),
                        delta_azimuth_deg=float(state["d_az"] or 0.0),
                    )
                    frame = sim_loop.next_frame(offset=offset, advance=not bool(state["paused"]))
                    panel_size = 2 * tile_size + _TILE_GAP
                    total_w = n_main_cols * panel_size + (n_main_cols - 1) * _PANEL_GAP
                    left = (width - total_w) // 2
                    top = (usable_h - panel_size) // 2 + (_STATUS_BAR_H if has_pred else 0)
                    stride = tile_size + _TILE_GAP
                    positions = [
                        (left, top),
                        (left + stride, top),
                        (left, top + stride),
                        (left + stride, top + stride),
                        (left + panel_size + _PANEL_GAP, top),
                    ]
                    rgb_list: list[np.ndarray] = [*frame.robot_rgb, frame.drone_rgb]
                    sizes = [tile_size] * len(CAM_ORDER) + [panel_size]
                    if session is not None:
                        active_steps = int(state["steps"] or 4)
                        pred_rgb, infer_ms = session.predict(frame, sample_steps=active_steps)
                        rgb_list.append(pred_rgb)
                        sizes.append(panel_size)
                        positions.append((left + 2 * (panel_size + _PANEL_GAP), top))
                        pause_tag = " [暂停]" if state["paused"] else ""
                        status_var.set(
                            f"step={frame.step}{pause_tag} | {active_steps}-step={infer_ms:.1f}ms "
                            f"({1000.0 / max(infer_ms, 1e-3):.1f} fps) | "
                            f"dist={frame.distance_m:.2f}m elev={frame.elevation_deg:.1f}° "
                            f"az={frame.azimuth_deg:.1f}° | "
                            "拖拽旋转 滚轮缩放 W/S/Q/E调距高 1/2/4切步数 Space暂停 R重置"
                        )
                        assert status_item is not None
                        canvas.coords(status_item, left, max(4, top - _STATUS_BAR_H + 2))

                    photos[:] = [
                        ImageTk.PhotoImage(
                            Image.fromarray(rgb).resize((size, size), Image.Resampling.LANCZOS), master=window
                        )
                        for rgb, size in zip(rgb_list, sizes, strict=True)
                    ]
                    for image_item, label_item, photo, (x, y) in zip(
                        image_items, label_items, photos, positions, strict=True
                    ):
                        canvas.coords(image_item, x, y)
                        canvas.itemconfigure(image_item, image=photo)
                        canvas.coords(label_item, x + _LABEL_INSET, y + _LABEL_INSET)
                    delay_ms = max(1, round((cfg.sim.dt - (perf_counter() - started)) * 1000))
                    next_draw = window.after(delay_ms, draw_frame)
                except (Exception, KeyboardInterrupt) as error:
                    frame_error = error
                    window.quit()

            next_draw = window.after_idle(draw_frame)
            try:
                window.mainloop()
            finally:
                window.after_cancel(next_draw)
        if frame_error is not None:
            raise frame_error
    finally:
        window.destroy()
