"""SPEC §3.1 的 episode schema v2/v3 校验（向后兼容 v2，v3 新增 fg_mask 与 dynamic_poses）。"""

import json
from collections.abc import Mapping

import numpy as np

from rvz.config import SCHEMA_VERSION, SCHEMA_VERSION_V2, SCHEMA_VERSION_V3, SUPPORTED_SCHEMA_VERSIONS
from rvz.geometry import CAM_ORDER as CAM_ORDER

_V2_REQUIRED_FIELDS = {
    "robot_rgb",
    "T_W_B",
    "T_B_Crobot",
    "K_robot",
    "drone_rgb",
    "T_W_Cdrone",
    "K_drone",
    "meta_json",
}
_V3_REQUIRED_FIELDS = _V2_REQUIRED_FIELDS | {"fg_mask", "dynamic_poses"}
_LAST_ROW = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def _check_pose(name: str, value: np.ndarray) -> None:
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} 含非有限值")
    if not np.allclose(value[..., 3, :], _LAST_ROW, rtol=0.0, atol=1e-6):
        raise ValueError(f"{name} 的最后一行必须为 [0,0,0,1]")
    rotation = value[..., :3, :3].astype(np.float64)
    identity = np.eye(3)
    if not np.allclose(np.swapaxes(rotation, -1, -2) @ rotation, identity, rtol=0.0, atol=1e-4):
        raise ValueError(f"{name} 的旋转矩阵不正交（容差 1e-4）")


def _check_array(name: str, value: np.ndarray | str, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.shape != shape:
        actual = getattr(value, "shape", None)
        raise ValueError(f"{name} 形状应为 {shape}，实际为 {actual}")
    if value.dtype != dtype:
        raise ValueError(f"{name} dtype 应为 {dtype}，实际为 {value.dtype}")
    return value


def parse_episode_meta(ep: Mapping[str, np.ndarray | str]) -> dict[str, object]:  # type: ignore[explicit-any]  # meta_json 为异构 JSON
    """解析并校验 episode 的 meta_json 与 schema_version。"""
    if "meta_json" not in ep:
        raise ValueError("episode 缺少字段：meta_json")
    meta_value = ep["meta_json"]
    if isinstance(meta_value, np.ndarray):
        if meta_value.shape != () or meta_value.dtype.kind != "U":
            raise ValueError("meta_json 必须是标量字符串")
        meta_text = str(meta_value.item())
    elif isinstance(meta_value, str):
        meta_text = meta_value
    else:
        raise ValueError("meta_json 必须是标量字符串")
    try:
        meta = json.loads(meta_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"meta_json 不是有效 JSON：{exc.msg}") from exc
    if not isinstance(meta, dict) or meta.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"meta_json.schema_version 必须为 {SUPPORTED_SCHEMA_VERSIONS} 之一")
    return meta


def validate_episode(ep: Mapping[str, np.ndarray | str]) -> None:
    """校验字段、形状、dtype、meta 和齐次位姿（兼容 schema v2 与 v3）；失败时抛出 ValueError。"""
    meta = parse_episode_meta(ep)
    version = int(meta["schema_version"])  # type: ignore[arg-type]
    expected_fields = _V2_REQUIRED_FIELDS if version == SCHEMA_VERSION_V2 else _V3_REQUIRED_FIELDS
    missing = sorted(expected_fields - set(ep))
    unexpected = sorted(set(ep) - expected_fields)
    if missing:
        raise ValueError(f"episode 缺少字段：{', '.join(missing)}")
    if unexpected:
        raise ValueError(f"episode 含未知字段：{', '.join(unexpected)}")

    robot_rgb = ep["robot_rgb"]
    if not isinstance(robot_rgb, np.ndarray) or robot_rgb.ndim != 5 or robot_rgb.shape[1:2] != (4,):
        raise ValueError("robot_rgb 形状应为 [T,4,H,W,3]")
    if robot_rgb.shape[-1] != 3 or robot_rgb.shape[0] < 1:
        raise ValueError("robot_rgb 形状应为 [T,4,H,W,3]，且 T>=1")
    if robot_rgb.dtype != np.uint8:
        raise ValueError(f"robot_rgb dtype 应为 uint8，实际为 {robot_rgb.dtype}")
    T = robot_rgb.shape[0]

    drone_rgb = ep["drone_rgb"]
    if not isinstance(drone_rgb, np.ndarray) or drone_rgb.ndim != 5 or drone_rgb.shape[0] != T:
        raise ValueError("drone_rgb 形状应为 [T,M,Hd,Wd,3]，且 T 与 robot_rgb 一致")
    if drone_rgb.shape[1] < 1 or drone_rgb.shape[-1] != 3:
        raise ValueError("drone_rgb 形状应为 [T,M,Hd,Wd,3]，且 M>=1")
    if drone_rgb.dtype != np.uint8:
        raise ValueError(f"drone_rgb dtype 应为 uint8，实际为 {drone_rgb.dtype}")
    M, Hd, Wd = int(drone_rgb.shape[1]), int(drone_rgb.shape[2]), int(drone_rgb.shape[3])

    _check_pose("T_W_B", _check_array("T_W_B", ep["T_W_B"], (T, 4, 4), np.dtype(np.float32)))
    _check_pose("T_B_Crobot", _check_array("T_B_Crobot", ep["T_B_Crobot"], (4, 4, 4), np.dtype(np.float32)))
    _check_pose("T_W_Cdrone", _check_array("T_W_Cdrone", ep["T_W_Cdrone"], (T, M, 4, 4), np.dtype(np.float32)))
    _check_array("K_robot", ep["K_robot"], (4, 3, 3), np.dtype(np.float32))
    _check_array("K_drone", ep["K_drone"], (3, 3), np.dtype(np.float32))

    if version == SCHEMA_VERSION_V3:
        fg_mask = _check_array("fg_mask", ep["fg_mask"], (T, M, Hd, Wd), np.dtype(np.uint8))
        if int(fg_mask.max()) > 2:
            raise ValueError(f"fg_mask 像素类别值必须在 [0, 2] 内，实际最大值 {int(fg_mask.max())}")
        dyn_poses = ep["dynamic_poses"]
        if not isinstance(dyn_poses, np.ndarray) or dyn_poses.ndim != 4 or dyn_poses.shape[0] != T:
            raise ValueError("dynamic_poses 形状应为 [T,D,4,4]")
        if dyn_poses.shape[2:] != (4, 4):
            raise ValueError(f"dynamic_poses 末两维应为 (4,4)，实际为 {dyn_poses.shape}")
        if dyn_poses.dtype != np.float32:
            raise ValueError(f"dynamic_poses dtype 应为 float32，实际为 {dyn_poses.dtype}")
        if dyn_poses.shape[1] > 0:
            _check_pose("dynamic_poses", dyn_poses)
