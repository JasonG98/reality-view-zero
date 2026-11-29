"""M7 四维分桶与基础指标汇总（SPEC §7.3、ARCH §5.6）。"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# SPEC §7.3 修订后分桶边界（基于 100-seed small_warehouse val/test 实测分布，记入 SPEC §12.1）。
DISTANCE_BUCKET_EDGES_M = (1.40, 1.80)
HEIGHT_BUCKET_EDGES_M = (0.80, 1.05)
YAW_RATE_BUCKET_EDGES_DEG = (2.0, 6.0)

BUCKET_SCHEMAS: dict[str, tuple[str, ...]] = {
    "distance": ("near(<1.40m)", "mid(1.40-1.80m)", "far(>=1.80m)"),
    "height": ("low(<0.80m)", "mid(0.80-1.05m)", "high(>=1.05m)"),
    "yaw_rate": ("straight(<2deg)", "gentle(2-6deg)", "sharp(>=6deg)"),
    "rig_state": ("normal", "spring_arm_shortened", "occlusion_hidden"),
}
VIEW_QUADRANT_BUCKETS: tuple[str, ...] = ("rear(|az|>=135deg)", "side(45-135deg)", "front_oblique(<45deg)")


@dataclass(frozen=True)
class MetricSummary:
    mean: float
    std: float


@dataclass(frozen=True)
class SampleBucketMeta:
    """单条评估样本的几何与诊断属性，用于 SPEC §7.3 四维分桶（M10 可选扩展视角象限）。"""

    distance_m: float
    height_m: float
    step_yaw_deg: float
    spring_arm_shortened: bool
    occlusion_hidden: bool
    view_azimuth_deg: float | None = None


@dataclass(frozen=True)
class BucketStats:
    """单个分桶的样本数与 LPIPS/PSNR/SSIM 统计；空桶指标为 None。"""

    count: int
    lpips: MetricSummary | None
    psnr: MetricSummary | None
    ssim: MetricSummary | None


def summarize_values(values: Sequence[float]) -> MetricSummary:
    """计算标量序列的均值与总体标准差（保留 6 位小数）。"""
    assert len(values) > 0, "summarize_values 不能为空序列"
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    assert math.isfinite(mean) and math.isfinite(std)
    return MetricSummary(mean=round(mean, 6), std=round(std, 6))


def bucketize(sample_meta: SampleBucketMeta) -> dict[str, str]:
    """将样本几何与诊断属性映射到 SPEC §7.3 四维分桶标签。"""
    near_lim, far_lim = DISTANCE_BUCKET_EDGES_M
    if sample_meta.distance_m < near_lim:
        dist_label = BUCKET_SCHEMAS["distance"][0]
    elif sample_meta.distance_m < far_lim:
        dist_label = BUCKET_SCHEMAS["distance"][1]
    else:
        dist_label = BUCKET_SCHEMAS["distance"][2]

    low_lim, high_lim = HEIGHT_BUCKET_EDGES_M
    if sample_meta.height_m < low_lim:
        height_label = BUCKET_SCHEMAS["height"][0]
    elif sample_meta.height_m < high_lim:
        height_label = BUCKET_SCHEMAS["height"][1]
    else:
        height_label = BUCKET_SCHEMAS["height"][2]

    straight_lim, sharp_lim = YAW_RATE_BUCKET_EDGES_DEG
    if sample_meta.step_yaw_deg < straight_lim:
        yaw_label = BUCKET_SCHEMAS["yaw_rate"][0]
    elif sample_meta.step_yaw_deg < sharp_lim:
        yaw_label = BUCKET_SCHEMAS["yaw_rate"][1]
    else:
        yaw_label = BUCKET_SCHEMAS["yaw_rate"][2]

    if sample_meta.occlusion_hidden:
        rig_label = "occlusion_hidden"
    elif sample_meta.spring_arm_shortened:
        rig_label = "spring_arm_shortened"
    else:
        rig_label = "normal"

    result: dict[str, str] = {
        "distance": dist_label,
        "height": height_label,
        "yaw_rate": yaw_label,
        "rig_state": rig_label,
    }
    if sample_meta.view_azimuth_deg is not None:
        abs_az = abs(sample_meta.view_azimuth_deg)
        if abs_az >= 135.0:
            result["view_quadrant"] = VIEW_QUADRANT_BUCKETS[0]
        elif abs_az >= 45.0:
            result["view_quadrant"] = VIEW_QUADRANT_BUCKETS[1]
        else:
            result["view_quadrant"] = VIEW_QUADRANT_BUCKETS[2]
    return result


def aggregate_buckets(
    sample_metas: Sequence[SampleBucketMeta],
    lpips_vals: Sequence[float],
    psnr_vals: Sequence[float],
    ssim_vals: Sequence[float],
) -> dict[str, dict[str, BucketStats]]:
    """按四维分桶（含 M10 非正后方数据的视角象限第 5 维）聚合逐样本指标；零样本桶返回 count=0。"""
    n = len(sample_metas)
    assert len(lpips_vals) == n and len(psnr_vals) == n and len(ssim_vals) == n

    has_view_quadrant = any(meta.view_azimuth_deg is not None for meta in sample_metas)
    grouped: dict[str, dict[str, tuple[list[float], list[float], list[float]]]] = {
        dim: {label: ([], [], []) for label in labels} for dim, labels in BUCKET_SCHEMAS.items()
    }
    if has_view_quadrant:
        grouped["view_quadrant"] = {label: ([], [], []) for label in VIEW_QUADRANT_BUCKETS}
    for meta, lp, ps, ss in zip(sample_metas, lpips_vals, psnr_vals, ssim_vals, strict=True):
        tags = bucketize(meta)
        for dim, label in tags.items():
            l_list, p_list, s_list = grouped[dim][label]
            l_list.append(lp)
            p_list.append(ps)
            s_list.append(ss)

    result: dict[str, dict[str, BucketStats]] = {}
    for dim, bucket_map in grouped.items():
        dim_stats: dict[str, BucketStats] = {}
        for label, (l_list, p_list, s_list) in bucket_map.items():
            if not l_list:
                dim_stats[label] = BucketStats(count=0, lpips=None, psnr=None, ssim=None)
            else:
                dim_stats[label] = BucketStats(
                    count=len(l_list),
                    lpips=summarize_values(l_list),
                    psnr=summarize_values(p_list),
                    ssim=summarize_values(s_list),
                )
        result[dim] = dim_stats
    return result
