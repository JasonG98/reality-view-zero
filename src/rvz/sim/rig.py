"""小车与无人机相机 rig；世界位姿均由实际 MuJoCo 状态读出。"""

import math
from dataclasses import dataclass, replace
from itertools import product

import mujoco
import numpy as np

from rvz.config import SimConfig
from rvz.geometry import CAM_ORDER, MARKER_LOCAL, gl_cam_to_cv_pose, invert, project, relative
from rvz.sim.layout import Layout, plan_path

ROBOT_BODY_Z = 0.1
ROBOT_HALF_EXTENTS = (0.30, 0.20, 0.10)
LOOKAT_HEIGHT_OFFSET_M = 0.15  # 无人机看向点相对小车中心抬高，落到车身中部
_ACTOR_MIN_ROBOT_CLEARANCE_M = 0.95
_ACTOR_MIN_PAIR_CLEARANCE_M = 0.95


def robot_poses(path: np.ndarray, n_steps: int, dt: float, speed: float) -> np.ndarray:
    """按定步弦长沿路径匀速采样 ``T_W_B`` (T,4,4)，z 向上、yaw 跟随平滑切线。"""
    points = np.asarray(path, dtype=np.float64)
    assert points.ndim == 2 and points.shape[1] == 2 and len(points) >= 1
    if n_steps == 1:
        pose = np.eye(4, dtype=np.float32)[None]
        pose[0, :2, 3] = points[0]
        pose[0, 2, 3] = ROBOT_BODY_Z
        return pose
    if len(points) < 2:
        raise ValueError("多步轨迹的路径至少需要两个点")
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if np.any(lengths <= 1e-10):
        raise ValueError("路径不能含重复相邻点")
    total_length = float(lengths.sum())
    step_length = speed * dt
    required_length = (n_steps - 1) * step_length
    if required_length > total_length + 1e-6:
        raise ValueError(f"路径总长 {total_length:.3f} m 小于轨迹所需 {required_length:.3f} m")

    positions = np.empty((n_steps, 2), dtype=np.float64)
    positions[0] = points[0]
    seg_index = 0
    for step in range(1, n_steps):
        prev = positions[step - 1]
        while seg_index < len(points) - 1 and float(np.linalg.norm(points[seg_index + 1] - prev)) < step_length:
            seg_index += 1
        if seg_index >= len(points) - 1:
            tail = points[-1] - prev
            tail_norm = float(np.linalg.norm(tail))
            if tail_norm >= step_length - 1e-5 and tail_norm > 1e-12:
                positions[step] = prev + tail * (step_length / tail_norm)
                continue
            raise ValueError(f"路径长度不足以按步长 {step_length:.4f} m 采样第 {step} 步")
        a, b = points[seg_index], points[seg_index + 1]
        direction = b - a
        offset = a - prev
        aa = float(np.dot(direction, direction))
        bb = 2.0 * float(np.dot(offset, direction))
        cc = float(np.dot(offset, offset)) - step_length * step_length
        discriminant = max(0.0, bb * bb - 4.0 * aa * cc)
        t = max(0.0, min(1.0, (-bb + math.sqrt(discriminant)) / (2.0 * aa)))
        positions[step] = a + t * direction

    tangents = np.empty_like(positions)
    tangents[0] = positions[1] - positions[0]
    tangents[-1] = positions[-1] - positions[-2]
    if n_steps > 2:
        tangents[1:-1] = positions[2:] - positions[:-2]
    yaws = np.arctan2(tangents[:, 1], tangents[:, 0])
    poses = np.repeat(np.eye(4, dtype=np.float64)[None], n_steps, axis=0)
    poses[:, 0, 0] = np.cos(yaws)
    poses[:, 0, 1] = -np.sin(yaws)
    poses[:, 1, 0] = np.sin(yaws)
    poses[:, 1, 1] = np.cos(yaws)
    poses[:, :2, 3] = positions
    poses[:, 2, 3] = ROBOT_BODY_Z
    return poses.astype(np.float32)


@dataclass(frozen=True)
class DroneTrajectory:
    """内部角单位为弧度；仅在构造 MjvCamera 时转换为度。"""

    lookat: np.ndarray
    distance: np.ndarray
    azimuth: np.ndarray
    elevation: np.ndarray

    def camera(self, step: int) -> mujoco.MjvCamera:
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = self.lookat[step]
        camera.distance = float(self.distance[step])
        camera.azimuth = math.degrees(float(self.azimuth[step]))
        camera.elevation = math.degrees(float(self.elevation[step]))
        return camera


def drone_trajectories(
    rng: np.random.Generator, layout: Layout, robot_world_poses: np.ndarray, cfg: SimConfig
) -> list[DroneTrajectory]:
    """生成独立平滑轨道；位置与位姿有效性由渲染后的真实 GL 相机检查。"""
    times = np.arange(cfg.steps, dtype=np.float64) * cfg.dt
    target_headings = np.unwrap(np.arctan2(robot_world_poses[:, 1, 0], robot_world_poses[:, 0, 0]).astype(np.float64))
    trajectories = []
    for drone_idx in range(cfg.n_drones):
        if cfg.drone_mode == "rear":
            azimuth = target_headings
        else:
            # 360° 自由机位按后方/侧方/斜前方三象限分层采样初始方位角，并叠加平滑环绕角速度。
            quadrant = drone_idx % 3
            if quadrant == 0:
                rel_az0_deg = float(rng.uniform(-45.0, 45.0))
            elif quadrant == 1:
                side_sign = -1.0 if bool(rng.integers(2)) else 1.0
                rel_az0_deg = side_sign * float(rng.uniform(55.0, 125.0))
            else:
                rel_az0_deg = float(rng.uniform(135.0, 225.0))
            orbit_rate_rad = math.radians(
                float(rng.uniform(-cfg.drone_orbit_speed_max_deg_s, cfg.drone_orbit_speed_max_deg_s))
            )
            azimuth = target_headings + math.radians(rel_az0_deg) + orbit_rate_rad * times

        distance_base = rng.uniform(cfg.drone_distance_min, cfg.drone_distance_max)
        distance = distance_base + 0.12 * np.sin(times * 0.8 + rng.uniform(0.0, 2.0 * math.pi))
        distance = np.clip(distance, cfg.drone_distance_min, cfg.drone_distance_max)
        elevation_base = math.radians(rng.uniform(cfg.drone_elevation_min_deg, cfg.drone_elevation_max_deg))
        elevation = elevation_base + 0.025 * np.sin(times * 0.6 + rng.uniform(0.0, 2.0 * math.pi))
        elevation = np.clip(
            elevation, math.radians(cfg.drone_elevation_min_deg), math.radians(cfg.drone_elevation_max_deg)
        )

        lookat = robot_world_poses[:, :3, 3].astype(np.float64).copy()
        lookat[:, 2] += LOOKAT_HEIGHT_OFFSET_M
        lookat[:, 0] = np.clip(lookat[:, 0], -layout.width / 2.0, layout.width / 2.0)
        lookat[:, 1] = np.clip(lookat[:, 1], -layout.depth / 2.0, layout.depth / 2.0)
        trajectories.append(
            DroneTrajectory(
                lookat=lookat.astype(np.float32),
                distance=distance.astype(np.float32),
                azimuth=azimuth.astype(np.float32),
                elevation=elevation.astype(np.float32),
            )
        )
    return trajectories


def set_body_pose(model: mujoco.MjModel, data: mujoco.MjData, body_name: str, pose: np.ndarray) -> None:
    """设置指定 free body 的 4×4 齐次位姿但不调 mj_forward（供多刚体批量写入）。"""
    assert pose.shape == (4, 4)
    body_id = model.body(body_name).id
    jnt_id = int(model.body_jntadr[body_id])
    assert jnt_id >= 0 and model.jnt_type[jnt_id] == mujoco.mjtJoint.mjJNT_FREE, f"{body_name} 必须带 freejoint"
    adr = int(model.jnt_qposadr[jnt_id])
    data.qpos[adr : adr + 3] = pose[:3, 3]
    quaternion = np.empty(4, dtype=np.float64)
    rotation = np.ascontiguousarray(pose[:3, :3], dtype=np.float64).reshape(9)
    mujoco.mju_mat2Quat(quaternion, rotation)
    data.qpos[adr + 3 : adr + 7] = quaternion


def set_robot_pose(model: mujoco.MjModel, data: mujoco.MjData, pose: np.ndarray) -> None:
    """设置小车 free joint 后仅做运动学求值；四元数不离开 MuJoCo 内部状态。"""
    set_body_pose(model, data, "robot", pose)
    mujoco.mj_forward(model, data)


def plan_dynamic_actor_poses(
    rng: np.random.Generator,
    layout: Layout,
    robot_world_poses: np.ndarray,
    cfg: SimConfig,
) -> np.ndarray:
    """为 M9 动态物体生成平滑、无碰撞且尽量进入小车邻域视野的运动学轨迹 `(T, D, 4, 4)`。"""
    num_actors = len(layout.dynamic_actors)
    num_steps = len(robot_world_poses)
    if num_actors == 0:
        return np.zeros((num_steps, 0, 4, 4), dtype=np.float32)

    speed_range = (0.40, 0.75) if cfg.prop_style_set == "in_dist" else (0.50, 0.95)
    robot_xy = robot_world_poses[:, :2, 3].astype(np.float64)
    actor_trajs: list[np.ndarray] = []

    for _actor_idx in range(num_actors):
        fallback: np.ndarray | None = None
        chosen: np.ndarray | None = None
        for _attempt in range(64):
            speed = float(rng.uniform(*speed_range))
            actor_layout = replace(layout, min_path_length=max(1.5, (num_steps - 1) * speed * cfg.dt))
            try:
                path = plan_path(actor_layout, rng)
                poses = robot_poses(path, num_steps, cfg.dt, speed)
            except ValueError:
                continue
            poses[:, 2, 3] = 0.0  # 动态推车底盘贴地，而非沿用小车中心高度
            cand_xy = poses[:, :2, 3].astype(np.float64)
            min_robot_dist = float(np.linalg.norm(cand_xy - robot_xy, axis=1).min())
            if min_robot_dist < _ACTOR_MIN_ROBOT_CLEARANCE_M:
                continue
            if any(
                float(np.linalg.norm(cand_xy - prev[:, :2, 3], axis=1).min()) < _ACTOR_MIN_PAIR_CLEARANCE_M
                for prev in actor_trajs
            ):
                continue
            if fallback is None:
                fallback = poses
            # 仅严格正后方模式需避开正后方跟随走廊，防止推车堵死第 0 步全段正后方无人机机位。
            if cfg.drone_mode == "rear":
                diff_xy = cand_xy - robot_xy
                local_xy = np.einsum("tji,tj->ti", robot_world_poses[:, :2, :2].astype(np.float64), diff_xy)
                in_rear_corridor = (
                    (local_xy[:, 0] >= -2.3) & (local_xy[:, 0] <= -0.35) & (np.abs(local_xy[:, 1]) <= 0.65)
                )
                if bool(np.any(in_rear_corridor)):
                    continue
            mid_start, mid_end = max(0, num_steps // 6), max(1, (5 * num_steps) // 6)
            mid_min_dist = float(np.linalg.norm(cand_xy[mid_start:mid_end] - robot_xy[mid_start:mid_end], axis=1).min())
            if 1.1 <= mid_min_dist <= 4.8:
                chosen = poses
                break
        if chosen is None:
            chosen = fallback
        if chosen is None:
            raise RuntimeError("无法为动态物体规划无碰撞运动轨迹")
        actor_trajs.append(chosen)

    return np.stack(actor_trajs, axis=1).astype(np.float32)


def read_gl_camera(renderer: mujoco.Renderer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取单目实际使用的双目平均相机，消除默认 IPD 造成的半眼距横移。"""
    left, right = renderer.scene.camera
    return (
        (np.asarray(left.pos, dtype=np.float64) + np.asarray(right.pos, dtype=np.float64)) / 2.0,
        (np.asarray(left.forward, dtype=np.float64) + np.asarray(right.forward, dtype=np.float64)) / 2.0,
        (np.asarray(left.up, dtype=np.float64) + np.asarray(right.up, dtype=np.float64)) / 2.0,
    )


def robot_camera_extrinsics(model: mujoco.MjModel, data: mujoco.MjData, T_W_B: np.ndarray) -> np.ndarray:
    """读取 4 路车体固定相机并返回 OpenCV 约定的 ``T_B_Crobot``。"""
    poses = []
    for name in CAM_ORDER:
        camera_id = model.camera(name).id
        rotation = np.asarray(data.cam_xmat[camera_id]).reshape(3, 3)
        pose = gl_cam_to_cv_pose(data.cam_xpos[camera_id], -rotation[:, 2], rotation[:, 1])
        poses.append(relative(T_W_B, pose))
    return np.asarray(poses, dtype=np.float32)


def drone_view_error(
    layout: Layout,
    T_W_C: np.ndarray,
    K: np.ndarray,
    T_W_B: np.ndarray,
    width: int,
    height: int,
    cfg: SimConfig,
    *,
    dynamic_poses_t: np.ndarray | None = None,
) -> str | None:
    """用实际世界位姿检查高度、AABB/动态物体 OBB 穿模及完整小车和标记的视锥可见性。"""
    position = T_W_C[:3, 3]
    if not cfg.drone_height_min <= position[2] <= cfg.drone_height_max:
        return f"无人机高度 {position[2]:.3f} 超出范围"
    for box in layout.boxes:
        if np.all(np.abs(position - box.center) < box.size / 2.0):
            return f"无人机位于几何体 {box.name} 内"
    if dynamic_poses_t is not None and len(dynamic_poses_t) > 0:
        for actor_pose in dynamic_poses_t:
            local_pos = actor_pose[:3, :3].T @ (position - actor_pose[:3, 3])
            if abs(local_pos[0]) < 0.35 and abs(local_pos[1]) < 0.23 and 0.0 <= local_pos[2] < 0.77:
                return "无人机位于动态物体包围盒内"
    corners = [
        (sx * ROBOT_HALF_EXTENTS[0], sy * ROBOT_HALF_EXTENTS[1], sz * ROBOT_HALF_EXTENTS[2])
        for sx, sy, sz in product((-1.0, 1.0), repeat=3)
    ]
    local_points = np.asarray([*corners, MARKER_LOCAL], dtype=np.float64)
    homogeneous = np.column_stack([local_points, np.ones(len(local_points))])
    points_world = (T_W_B @ homogeneous.T).T[:, :3]
    uv, depth = project(K, invert(T_W_C), points_world)
    if np.any(depth <= 0.05):
        return "小车或朝向标记位于相机后方/近裁剪面"
    if (
        np.any(uv[:, 0] < 0.0)
        or np.any(uv[:, 0] > width - 1)
        or np.any(uv[:, 1] < 0.0)
        or np.any(uv[:, 1] > height - 1)
    ):
        return "小车或朝向标记超出视野"
    return None
