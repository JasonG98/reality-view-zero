"""M7 图表绘制（纯 Pillow，零额外依赖）：漂移曲线、质量-延迟帕累托图与多模型定性对比网格。"""

import math
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw

_PALETTE: tuple[tuple[int, int, int], ...] = (
    (31, 119, 180),
    (214, 39, 40),
    (44, 160, 44),
    (255, 127, 14),
    (148, 103, 189),
    (23, 190, 207),
    (227, 119, 194),
    (140, 86, 75),
    (188, 189, 34),
    (60, 75, 110),
    (0, 150, 136),
    (120, 120, 128),
)


def _draw_y_axis_grid(
    draw: ImageDraw.ImageDraw,
    *,
    pad_l: int,
    pad_t: int,
    plot_w: int,
    plot_h: int,
    y_min: float,
    y_max: float,
) -> None:
    """绘制 6 条水平参考网格与纵轴刻度，漂移曲线与帕累托图共用。"""
    for tick_idx in range(6):
        frac = tick_idx / 5.0
        y = round(pad_t + plot_h * (1.0 - frac))
        val = y_min + frac * (y_max - y_min)
        draw.line([(pad_l, y), (pad_l + plot_w, y)], fill=(225, 228, 234), width=1)
        draw.text((12, y - 6), f"{val:.3f}", fill=(80, 84, 92))


def plot_drift_curves(
    series: Sequence[tuple[str, Sequence[float]]],
    out_path: str | Path,
    *,
    title: str = "10-Step Rollout LPIPS Drift Curves",
) -> Path:
    """用 Pillow 绘制多模型 10 步滚动 LPIPS 曲线图（右侧独立图例栏）并保存为 PNG。"""
    if not series:
        raise ValueError("series 不能为空")
    width, height = 1120, 500
    pad_l, pad_r, pad_t, pad_b = 76, 390, 56, 70
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = [float(v) for _, ys in series for v in ys]
    max_steps = max(len(ys) for _, ys in series)
    y_min = max(0.0, min(all_vals) - 0.012)
    y_max = max(all_vals) + 0.015
    if y_max <= y_min:
        y_max = y_min + 0.1

    img = Image.new("RGB", (width, height), (250, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.text((pad_l, 16), title, fill=(25, 25, 30))

    _draw_y_axis_grid(draw, pad_l=pad_l, pad_t=pad_t, plot_w=plot_w, plot_h=plot_h, y_min=y_min, y_max=y_max)

    # 绘制坐标轴与横轴刻度；长滚动序列（如 K=30）按步长抽稀标签并始终保留首尾 k1/kK。
    draw.line([(pad_l, pad_t), (pad_l, pad_t + plot_h)], fill=(60, 64, 72), width=2)
    draw.line([(pad_l, pad_t + plot_h), (pad_l + plot_w, pad_t + plot_h)], fill=(60, 64, 72), width=2)
    tick_stride = 1 if max_steps <= 15 else max(2, math.ceil((max_steps - 1) / 9))
    for step_idx in range(max_steps):
        if step_idx == 0 or step_idx == max_steps - 1 or step_idx % tick_stride == 0:
            x = pad_l if max_steps == 1 else round(pad_l + plot_w * step_idx / (max_steps - 1))
            draw.line([(x, pad_t + plot_h), (x, pad_t + plot_h + 5)], fill=(60, 64, 72), width=1)
            draw.text((x - 8, pad_t + plot_h + 10), f"k{step_idx + 1}", fill=(60, 64, 72))
    draw.text((pad_l + plot_w // 2 - 48, height - 24), "Rollout Step (K)", fill=(40, 44, 52))

    # 右侧独立图例栏，避免遮挡曲线。
    legend_x = pad_l + plot_w + 22
    legend_y = pad_t + 6
    dot_r = 2 if max_steps > 15 else 4
    for idx, (label, ys) in enumerate(series):
        color = _PALETTE[idx % len(_PALETTE)]
        pts: list[tuple[int, int]] = []
        for step_idx, val in enumerate(ys):
            x = pad_l if len(ys) == 1 else round(pad_l + plot_w * step_idx / (len(ys) - 1))
            y = round(pad_t + plot_h * (1.0 - (float(val) - y_min) / (y_max - y_min)))
            pts.append((x, y))
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=3)
        for x, y in pts:
            draw.ellipse([(x - dot_r, y - dot_r), (x + dot_r, y + dot_r)], fill=color, outline=(255, 255, 255))
        ly = legend_y + idx * 24
        draw.line([(legend_x, ly + 6), (legend_x + 22, ly + 6)], fill=color, width=3)
        draw.text((legend_x + 28, ly), f"{label} ({ys[0]:.4f}->{ys[-1]:.4f})", fill=(30, 34, 40))

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    img.save(target)
    return target


def plot_pareto_steps(
    points: Sequence[tuple[str, float, float]],
    out_path: str | Path,
    *,
    title: str = "Quality vs End-to-End Latency (LPIPS vs log ms)",
) -> Path:
    """绘制 (label, latency_ms, lpips) 对数延迟帕累托散点图（自动避免标签重叠）。"""
    if not points:
        raise ValueError("points 不能为空")
    width, height = 940, 500
    pad_l, pad_r, pad_t, pad_b = 76, 220, 54, 68
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs = [max(float(p[1]), 1.0) for p in points]
    ys = [float(p[2]) for p in points]
    lx_min = math.log10(min(xs) * 0.75)
    lx_max = math.log10(max(xs) * 1.25)
    if lx_max <= lx_min:
        lx_max = lx_min + 1.0
    y_min = max(0.0, min(ys) - 0.012)
    y_max = max(ys) + 0.015
    if y_max <= y_min:
        y_max = y_min + 0.1

    img = Image.new("RGB", (width, height), (250, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.text((pad_l, 16), title, fill=(25, 25, 30))

    _draw_y_axis_grid(draw, pad_l=pad_l, pad_t=pad_t, plot_w=plot_w, plot_h=plot_h, y_min=y_min, y_max=y_max)

    # 对数横轴刻度（覆盖 5ms–500ms 常见端到端区间）。
    for tick_ms in (5, 10, 20, 50, 100, 250, 500):
        lt = math.log10(float(tick_ms))
        if lx_min <= lt <= lx_max:
            x = round(pad_l + plot_w * (lt - lx_min) / (lx_max - lx_min))
            draw.line([(x, pad_t), (x, pad_t + plot_h)], fill=(235, 237, 242), width=1)
            draw.text((x - 14, pad_t + plot_h + 10), f"{tick_ms}ms", fill=(80, 84, 92))

    draw.line([(pad_l, pad_t), (pad_l, pad_t + plot_h)], fill=(60, 64, 72), width=2)
    draw.line([(pad_l, pad_t + plot_h), (pad_l + plot_w, pad_t + plot_h)], fill=(60, 64, 72), width=2)
    draw.text((pad_l + plot_w // 2 - 76, height - 24), "End-to-End Latency (ms, log scale)", fill=(40, 44, 52))

    # 计算散点坐标并按纵坐标排序后做轻量避让，确保标签互不重叠。
    plotted: list[tuple[int, int, int, str, float]] = []
    for idx, (label, ms, lp) in enumerate(points):
        px = round(pad_l + plot_w * (math.log10(max(ms, 1.0)) - lx_min) / (lx_max - lx_min))
        py = round(pad_t + plot_h * (1.0 - (lp - y_min) / (y_max - y_min)))
        plotted.append((idx, px, py, label, lp))

    placed_ys: list[tuple[int, int]] = []
    for idx, px, py, label, lp in sorted(plotted, key=lambda item: item[2]):
        color = _PALETTE[idx % len(_PALETTE)]
        draw.ellipse([(px - 6, py - 6), (px + 6, py + 6)], fill=color, outline=(255, 255, 255))
        tx = px + 10
        ty = max(pad_t + 4, py - 6)
        for prev_x, prev_y in placed_ys:
            if abs(tx - prev_x) < 165 and abs(ty - prev_y) < 16:
                ty = prev_y + 16
        placed_ys.append((tx, ty))
        if abs(ty + 5 - py) > 6:
            draw.line([(px + 6, py), (tx - 2, ty + 5)], fill=(170, 175, 185), width=1)
        draw.text((tx, ty), f"{label}: {lp:.4f}", fill=(30, 34, 40))

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    img.save(target)
    return target


def build_qualitative_panel(
    rows: Sequence[tuple[str, Sequence[tuple[str, Path]]]],
    out_path: str | Path,
    *,
    tile_size: int = 192,
) -> Path:
    """将多样例 × 多模型预测图拼为一张高可读性横向定性对比矩阵图。"""
    if not rows:
        raise ValueError("rows 不能为空")
    num_cols = max(len(cols) for _, cols in rows)
    row_label_w = 136
    col_header_h = 28
    canvas = Image.new("RGB", (row_label_w + num_cols * tile_size, col_header_h + len(rows) * tile_size), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    first_cols = rows[0][1]
    for col_idx, (col_title, _) in enumerate(first_cols):
        draw.text((row_label_w + col_idx * tile_size + 6, 7), col_title, fill=(235, 238, 245))

    for row_idx, (row_title, cols) in enumerate(rows):
        y = col_header_h + row_idx * tile_size
        draw.text((8, y + tile_size // 2 - 8), row_title, fill=(220, 228, 240))
        for col_idx, (_, img_path) in enumerate(cols):
            img = Image.open(img_path).convert("RGB")
            if img.size != (tile_size, tile_size):
                img = img.resize((tile_size, tile_size), Image.Resampling.NEAREST)
            canvas.paste(img, (row_label_w + col_idx * tile_size, y))

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target)
    return target
