"""AWS RoboMaker 小型仓库资产加载与车载相机 MJCF 组装。"""

import json
import math
from collections import deque
from collections.abc import Iterable
from dataclasses import replace
from functools import cache
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import mujoco
import numpy as np

from rvz.config import SimConfig
from rvz.geometry import CAM_ORDER, MARKER_LOCAL, SIDE_CAMERAS
from rvz.sim.layout import Box, Layout, Light, occupied_grid, required_path_length, validate_layout
from rvz.sim.rig import ROBOT_BODY_Z

MIN_OFFSCREEN_BUFFER = 640
_CAMERA_NEAR_SCALE = 0.001
_WAREHOUSE_CLEARANCE_M = 0.85
_WAREHOUSE_BOUNDS_GROUP = 3
_SCENE_SEED_OFFSET = 3_000_017
_PROP_MIN_SPACING_M = 1.65
_PROP_WALL_MARGIN_M = 1.25
_WAREHOUSE_ASSET = Path(__file__).with_name("assets") / "small_warehouse.zip"

# 严禁使用高 R+B 低 G 的品红/紫色系，防止干扰车头发光品红灯标质心检测。
_IN_DIST_PROP_PALETTES: tuple[tuple[tuple[float, float, float, float], tuple[float, float, float, float]], ...] = (
    ((0.14, 0.38, 0.72, 1.0), (0.78, 0.42, 0.14, 1.0)),  # 钴蓝底座 + 橙棕箱体
    ((0.10, 0.48, 0.44, 1.0), (0.68, 0.56, 0.24, 1.0)),  # 青绿底座 + 土黄箱体
    ((0.28, 0.34, 0.42, 1.0), (0.18, 0.52, 0.68, 1.0)),  # 钢灰底座 + 天蓝箱体
)
_OOD_PROP_PALETTES: tuple[tuple[tuple[float, float, float, float], tuple[float, float, float, float]], ...] = (
    ((0.72, 0.18, 0.16, 1.0), (0.86, 0.68, 0.16, 1.0)),  # 朱红底座 + 亮黄箱体
    ((0.16, 0.54, 0.24, 1.0), (0.82, 0.32, 0.12, 1.0)),  # 翠绿底座 + 亮橙箱体
    ((0.18, 0.22, 0.28, 1.0), (0.20, 0.68, 0.52, 1.0)),  # 深炭底座 + 薄荷绿箱体
)
_IN_DIST_PROP_SIZES: tuple[tuple[float, float, float], ...] = (
    (0.66, 0.54, 0.68),
    (0.76, 0.62, 0.84),
    (0.58, 0.58, 0.96),
)
_OOD_PROP_SIZES: tuple[tuple[float, float, float], ...] = (
    (0.46, 0.92, 0.76),
    (0.88, 0.48, 1.08),
    (0.52, 0.52, 1.18),
)
_IN_DIST_ACTOR_COLORS: tuple[tuple[float, float, float, float], ...] = (
    (0.14, 0.42, 0.78, 1.0),
    (0.80, 0.40, 0.12, 1.0),
)
_OOD_ACTOR_COLORS: tuple[tuple[float, float, float, float], ...] = (
    (0.76, 0.16, 0.18, 1.0),
    (0.16, 0.58, 0.28, 1.0),
)
_ROBOT_CAMERA_POSES = {
    "front": ((0.30, 0.0, 0.20), (0.0, -1.0, 0.0, 0.0, 0.0, 1.0)),
    "left": ((0.0, 0.20, 0.20), (1.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
    "right": ((0.0, -0.20, 0.20), (-1.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
    "back": ((-0.30, 0.0, 0.20), (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)),
}
_ROBOT_MATERIALS = """
<asset>
  <material name="robot_shell" rgba="0.82 0.86 0.87 1" specular="0.4" shininess="0.45"/>
  <material name="robot_trim" rgba="0.075 0.09 0.105 1" specular="0.22"/>
  <material name="robot_rubber" rgba="0.034 0.039 0.044 1" specular="0.04"/>
  <material name="robot_alloy" rgba="0.31 0.36 0.41 1" specular="0.45"/>
  <material name="robot_accent" rgba="0.94 0.32 0.055 1" specular="0.28"/>
  <material name="robot_glass" rgba="0.027 0.048 0.083 1" specular="0.65" shininess="0.6"/>
  <material name="robot_headlight" rgba="0.67 0.86 1 1" emission="0.45"/>
  <material name="robot_taillight" rgba="0.91 0.075 0.045 1" emission="0.45"/>
  <material name="marker_material" rgba="1 0.02 0.86 1" emission="1"/>
</asset>
"""
_ROBOT_DETAILS = """
<body>
  <freejoint/>
  <geom name="robot_bumper" type="mesh" mesh="robot_bumper_mesh" pos="0 0 -0.028" material="robot_trim"/>
  <geom name="robot_body" type="mesh" mesh="robot_body_mesh" pos="0 0 0.034" material="robot_shell"/>
  <geom name="robot_top_deck" type="mesh" mesh="robot_deck_mesh" pos="-0.024 0 0.091" material="robot_trim"/>
  <geom name="robot_front_trim" type="box" pos="0.284 0 0.018" size="0.006 0.106 0.012" material="robot_accent"/>
  <geom name="robot_rear_trim" type="box" pos="-0.284 0 0.018" size="0.006 0.106 0.012" material="robot_trim"/>
  <geom name="robot_front_camera_pod" type="box" pos="0.253 0 0.102" size="0.035 0.041 0.027" material="robot_trim"/>
  <geom name="robot_front_lens" type="cylinder" pos="0.29 0 0.108" size="0.017 0.005" xyaxes="0 1 0 0 0 1"
        material="robot_glass"/>
  <geom name="robot_rear_camera_pod" type="box" pos="-0.254 0 0.103" size="0.033 0.035 0.024" material="robot_trim"/>
  <geom name="robot_rear_lens" type="cylinder" pos="-0.288 0 0.109" size="0.013 0.005" xyaxes="0 1 0 0 0 1"
        material="robot_glass"/>
  <geom name="robot_beacon_base" type="cylinder" pos="0.2 0 0.105" size="0.049 0.023" material="robot_trim"/>
</body>
"""


def _numbers(values: Iterable[float]) -> str:
    return " ".join(f"{float(value):.6g}" for value in values)


def _chamfered_box_mesh() -> tuple[str, str]:
    """生成带倒角的长方体顶点与面索引，三种车壳按比例复用同一份网格。"""
    corners = ((1, 0.8), (0.8, 1), (-0.8, 1), (-1, 0.8), (-1, -0.8), (-0.8, -1), (0.8, -1), (1, -0.8))
    rings = ((-1.0, 0.93), (-0.68, 1.0), (0.62, 1.0), (1.0, 0.90))
    vertices = _numbers(
        coordinate for height, profile in rings for x, y in corners for coordinate in (x * profile, y * profile, height)
    )
    faces = [(0, index + 1, index) for index in range(1, len(corners) - 1)]
    for ring in range(len(rings) - 1):
        first = ring * len(corners)
        for index in range(len(corners)):
            current = first + index
            following = first + (index + 1) % len(corners)
            faces.extend(
                (
                    (current, following, following + len(corners)),
                    (current, following + len(corners), current + len(corners)),
                )
            )
    last = (len(rings) - 1) * len(corners)
    faces.extend((last, last + index, last + index + 1) for index in range(1, len(corners) - 1))
    return vertices, _numbers(index for face in faces for index in face)


_ROBOT_MESH_VERTICES, _ROBOT_MESH_FACES = _chamfered_box_mesh()


def _with_robot(root: ElementTree.Element, cfg: SimConfig) -> str:
    visual, assets, worldbody = root.find("visual"), root.find("asset"), root.find("worldbody")
    assert visual is not None and assets is not None and worldbody is not None
    buffer_size = str(max(MIN_OFFSCREEN_BUFFER, cfg.robot_res, cfg.drone_res))
    ElementTree.SubElement(
        visual, "global", {"fovy": f"{cfg.fovy_deg:.6g}", "offwidth": buffer_size, "offheight": buffer_size}
    )
    # 近裁剪面按场景范围缩放，低机位广角需要保留紧邻车轮的地面。
    ElementTree.SubElement(visual, "map", {"znear": str(_CAMERA_NEAR_SCALE)})
    assets.extend(ElementTree.fromstring(_ROBOT_MATERIALS))
    for name, size in (
        ("robot_bumper_mesh", (0.297, 0.171, 0.046)),
        ("robot_body_mesh", (0.285, 0.185, 0.05)),
        ("robot_deck_mesh", (0.187, 0.131, 0.01)),
    ):
        ElementTree.SubElement(
            assets,
            "mesh",
            {"name": name, "vertex": _ROBOT_MESH_VERTICES, "face": _ROBOT_MESH_FACES, "scale": _numbers(size)},
        )

    robot = ElementTree.fromstring(_ROBOT_DETAILS)
    robot.attrib.update(name="robot", pos=f"0 0 {ROBOT_BODY_Z}")
    worldbody.append(robot)
    ElementTree.SubElement(
        robot,
        "geom",
        {
            "name": "heading_marker",
            "type": "sphere",
            "pos": _numbers(MARKER_LOCAL),
            "size": "0.055",
            "material": "marker_material",
        },
    )
    for side in (-1, 1):
        for end, x in (("front", 0.176), ("back", -0.176)):
            for part, offset, radius, half_width, material in (
                ("tire", 0.167, 0.066, 0.026, "robot_rubber"),
                ("rim", 0.192, 0.042, 0.004, "robot_alloy"),
                ("hub", 0.196, 0.015, 0.003, "robot_trim"),
            ):
                ElementTree.SubElement(
                    robot,
                    "geom",
                    {
                        "name": f"robot_{end}_{side}_{part}",
                        "type": "cylinder",
                        "pos": _numbers((x, side * offset, -0.034)),
                        "size": _numbers((radius, half_width)),
                        "xyaxes": "1 0 0 0 0 1",
                        "material": material,
                    },
                )
        for name, x, height, material in (
            ("headlight", 0.287, 0.050, "robot_headlight"),
            ("taillight", -0.287, 0.050, "robot_taillight"),
        ):
            ElementTree.SubElement(
                robot,
                "geom",
                {
                    "name": f"robot_{name}_{side}",
                    "type": "box",
                    "pos": _numbers((x, side * 0.116, height)),
                    "size": "0.006 0.035 0.007",
                    "material": material,
                },
            )
        ElementTree.SubElement(
            robot,
            "geom",
            {
                "name": f"robot_side_camera_{side}",
                "type": "box",
                "pos": _numbers((0, side * 0.163, 0.097)),
                "size": "0.035 0.022 0.020",
                "material": "robot_trim",
            },
        )
    for geom in robot.iter("geom"):
        geom.attrib.update(contype="0", conaffinity="0")
    for name in CAM_ORDER:
        position, xyaxes = _ROBOT_CAMERA_POSES[name]
        fovy = cfg.fovy_deg
        if name in SIDE_CAMERAS:
            tilt = math.radians(cfg.robot_side_down_deg) * (1.0 if name == "left" else -1.0)
            xyaxes = (*xyaxes[:3], 0.0, math.sin(tilt), math.cos(tilt))
            fovy = cfg.robot_side_fovy_deg
        ElementTree.SubElement(
            robot,
            "camera",
            {"name": name, "pos": _numbers(position), "xyaxes": _numbers(xyaxes), "fovy": f"{fovy:.6g}"},
        )
    return ElementTree.tostring(root, encoding="unicode")


def _largest_free_component(occupied: np.ndarray) -> int:
    """BFS 统计二维占用栅格最大空闲连通分量大小，避免随机障碍堵死主走廊。"""
    free = ~occupied
    rows, cols = free.shape
    visited = np.zeros_like(free)
    best = 0
    for r in range(rows):
        for c in range(cols):
            if not free[r, c] or visited[r, c]:
                continue
            queue = deque([(r, c)])
            visited[r, c] = True
            count = 0
            while queue:
                cr, cc = queue.popleft()
                count += 1
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and free[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        queue.append((nr, nc))
            if count > best:
                best = count
    return best


@cache
def _load_warehouse_archive() -> tuple[str, float, float, tuple[Box, ...], dict[str, bytes]]:
    with ZipFile(_WAREHOUSE_ASSET) as archive:
        xml_text = archive.read("warehouse.xml").decode("utf-8")
        navigation = json.loads(archive.read("navigation.json"))
        assets = {name: archive.read(name) for name in archive.namelist() if name.endswith((".obj", ".png"))}
    width, depth = float(navigation["size"][0]), float(navigation["size"][1])
    boxes = tuple(
        Box(
            name=name,
            kind="wall" if name.startswith("wall_") else "obstacle",
            center=np.asarray(bounds["center"], dtype=np.float32),
            size=np.asarray(bounds["size"], dtype=np.float32),
            rgba=np.ones(4, dtype=np.float32),
        )
        for name, bounds in navigation["boxes"].items()
    )
    return xml_text, width, depth, boxes, assets


def _apply_appearance_randomization(root: ElementTree.Element, rng: np.random.Generator, prop_style_set: str) -> None:
    scale_lo, scale_hi = (0.85, 1.15) if prop_style_set == "in_dist" else (0.75, 1.25)
    headlight = root.find("visual/headlight")
    if headlight is not None:
        amb_gain = float(rng.uniform(scale_lo, scale_hi))
        diff_gain = float(rng.uniform(scale_lo, scale_hi))
        base_amb = np.array([float(v) for v in headlight.attrib.get("ambient", "0.38 0.38 0.38").split()])
        base_diff = np.array([float(v) for v in headlight.attrib.get("diffuse", "0.32 0.32 0.32").split()])
        headlight.attrib["ambient"] = _numbers(np.clip(base_amb * amb_gain, 0.20, 0.65))
        headlight.attrib["diffuse"] = _numbers(np.clip(base_diff * diff_gain, 0.18, 0.60))

    assets = root.find("asset")
    if assets is not None:
        tint = rng.uniform(scale_lo, scale_hi, size=3)
        for mat in assets.findall("material"):
            name = mat.attrib.get("name", "")
            if name.startswith("mat_Ground") or name.startswith("mat_Wall") or name.startswith("mat_Shelf"):
                # 为材质附加可控亮度与轻微色温扰动，保证画面既不过暗也保持纹理对比度。
                local_tint = np.clip(tint * rng.uniform(0.92, 1.08, size=3), 0.55, 1.25)
                mat.attrib["rgba"] = _numbers((*local_tint, 1.0))

    worldbody = root.find("worldbody")
    if worldbody is not None:
        for light in worldbody.findall("light"):
            pos = np.array([float(v) for v in light.attrib.get("pos", "0 0 8.5").split()])
            pos[:2] += rng.uniform(-1.5, 1.5, size=2)
            light.attrib["pos"] = _numbers(pos)
            base_diff = np.array([float(v) for v in light.attrib.get("diffuse", "0.5 0.5 0.5").split()])
            light_tint = np.clip(base_diff * rng.uniform(scale_lo, scale_hi, size=3), 0.25, 0.90)
            light.attrib["diffuse"] = _numbers(light_tint)


def _inject_static_props(
    worldbody: ElementTree.Element,
    width: float,
    depth: float,
    base_boxes: tuple[Box, ...],
    cfg: SimConfig,
    rng: np.random.Generator,
) -> tuple[tuple[Box, ...], tuple[str, ...]]:
    if cfg.num_static_props <= 0:
        return base_boxes, ()

    clearance = max(cfg.robot_radius, _WAREHOUSE_CLEARANCE_M)
    base_occ = occupied_grid(width, depth, cfg.grid_resolution, clearance, base_boxes)
    base_largest = _largest_free_component(base_occ)
    free_cells = np.argwhere(~base_occ)
    sizes_pool = _IN_DIST_PROP_SIZES if cfg.prop_style_set == "in_dist" else _OOD_PROP_SIZES
    palettes = _IN_DIST_PROP_PALETTES if cfg.prop_style_set == "in_dist" else _OOD_PROP_PALETTES

    placed_boxes: list[Box] = list(base_boxes)
    placed_xy: list[np.ndarray] = []
    prop_geoms: list[str] = []
    for idx in range(cfg.num_static_props):
        for _attempt in range(180):
            cell = free_cells[int(rng.integers(len(free_cells)))]
            cx = (float(cell[1]) + 0.5) * cfg.grid_resolution - width / 2.0
            cy = (float(cell[0]) + 0.5) * cfg.grid_resolution - depth / 2.0
            if abs(cx) > width / 2.0 - _PROP_WALL_MARGIN_M or abs(cy) > depth / 2.0 - _PROP_WALL_MARGIN_M:
                continue
            xy = np.array([cx, cy], dtype=np.float64)
            if any(float(np.linalg.norm(xy - prev)) < _PROP_MIN_SPACING_M for prev in placed_xy):
                continue
            sx, sy, sz = sizes_pool[int(rng.integers(len(sizes_pool)))]
            if bool(rng.integers(2)):
                sx, sy = sy, sx
            cand_box = Box(
                name=f"rand_prop_{idx}",
                kind="prop",
                center=np.array([cx, cy, sz / 2.0], dtype=np.float32),
                size=np.array([sx, sy, sz], dtype=np.float32),
                rgba=np.ones(4, dtype=np.float32),
            )
            trial_boxes = (*placed_boxes, cand_box)
            trial_occ = occupied_grid(width, depth, cfg.grid_resolution, clearance, trial_boxes)
            if _largest_free_component(trial_occ) < max(64, int(0.72 * base_largest)):
                continue

            base_rgba, top_rgba = palettes[int(rng.integers(len(palettes)))]
            base_h = sz * 0.34
            top_h = sz - base_h
            base_name = f"rand_prop_{idx}_base"
            top_name = f"rand_prop_{idx}_top"
            ElementTree.SubElement(
                worldbody,
                "geom",
                {
                    "name": base_name,
                    "type": "box",
                    "pos": _numbers((cx, cy, base_h / 2.0)),
                    "size": _numbers((sx / 2.0, sy / 2.0, base_h / 2.0)),
                    "rgba": _numbers(base_rgba),
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
            ElementTree.SubElement(
                worldbody,
                "geom",
                {
                    "name": top_name,
                    "type": "box",
                    "pos": _numbers((cx, cy, base_h + top_h / 2.0)),
                    "size": _numbers((sx * 0.42, sy * 0.42, top_h / 2.0)),
                    "rgba": _numbers(top_rgba),
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
            placed_boxes.append(cand_box)
            placed_xy.append(xy)
            prop_geoms.extend((base_name, top_name))
            break
    return tuple(placed_boxes), tuple(prop_geoms)


def _inject_dynamic_actors(
    worldbody: ElementTree.Element,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> tuple[str, ...]:
    if cfg.num_dynamic_actors <= 0:
        return ()
    palette = _IN_DIST_ACTOR_COLORS if cfg.prop_style_set == "in_dist" else _OOD_ACTOR_COLORS
    actor_names: list[str] = []
    for idx in range(cfg.num_dynamic_actors):
        accent = palette[(idx + int(rng.integers(len(palette)))) % len(palette)]
        body_name = f"dyn_actor_{idx}"
        body = ElementTree.SubElement(worldbody, "body", {"name": body_name, "pos": "0 0 0"})
        ElementTree.SubElement(body, "freejoint", {"name": f"dyn_joint_{idx}"})
        # 运动学载货推车 / AGV（底盘 + 轮组 + 货箱 + 推杆），高度 0.78m 便于在四路相机中清晰辨识运动方向。
        parts = (
            (f"{body_name}_chassis", "box", (0.0, 0.0, 0.14), (0.34, 0.22, 0.08), (0.20, 0.23, 0.27, 1.0)),
            (f"{body_name}_cargo", "box", (0.03, 0.0, 0.44), (0.26, 0.18, 0.22), accent),
            (f"{body_name}_cap", "box", (0.03, 0.0, 0.71), (0.20, 0.14, 0.05), (0.88, 0.86, 0.80, 1.0)),
            (f"{body_name}_handle", "box", (-0.31, 0.0, 0.46), (0.025, 0.18, 0.26), (0.14, 0.16, 0.18, 1.0)),
        )
        for name, geom_type, pos, size, rgba in parts:
            ElementTree.SubElement(
                body,
                "geom",
                {
                    "name": name,
                    "type": geom_type,
                    "pos": _numbers(pos),
                    "size": _numbers(size),
                    "rgba": _numbers(rgba),
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
        for side in (-1, 1):
            for end, x in (("f", 0.22), ("b", -0.22)):
                ElementTree.SubElement(
                    body,
                    "geom",
                    {
                        "name": f"{body_name}_wheel_{end}_{side}",
                        "type": "cylinder",
                        "pos": _numbers((x, side * 0.21, 0.06)),
                        "size": "0.06 0.025",
                        "xyaxes": "1 0 0 0 0 1",
                        "rgba": "0.05 0.05 0.06 1",
                        "contype": "0",
                        "conaffinity": "0",
                    },
                )
        actor_names.append(body_name)
    return tuple(actor_names)


def _compile_scene(
    cfg: SimConfig,
    seed: int | None,
) -> tuple[Layout, mujoco.MjModel]:
    xml_text, width, depth, base_boxes, assets = _load_warehouse_archive()
    root = ElementTree.fromstring(xml_text)
    worldbody = root.find("worldbody")
    assert worldbody is not None

    rng = np.random.default_rng((seed if seed is not None else 0) + _SCENE_SEED_OFFSET)
    if cfg.randomize_scene and cfg.randomize_appearance:
        _apply_appearance_randomization(root, rng, cfg.prop_style_set)

    if cfg.randomize_scene:
        boxes, static_prop_geoms = _inject_static_props(worldbody, width, depth, base_boxes, cfg, rng)
        dynamic_actors = _inject_dynamic_actors(worldbody, cfg, rng)
    else:
        boxes = base_boxes
        static_prop_geoms = ()
        dynamic_actors = ()

    # 弹簧臂检测与位姿校验共用全部静态障碍边界，保留原始货架空隙的真实可见性。
    for box in boxes:
        ElementTree.SubElement(
            worldbody,
            "geom",
            {
                "name": f"nav_{box.name}",
                "type": "box",
                "pos": _numbers(box.center),
                "size": _numbers(box.size / 2.0),
                "group": str(_WAREHOUSE_BOUNDS_GROUP),
                "contype": "0",
                "conaffinity": "0",
            },
        )
    model = mujoco.MjModel.from_xml_string(_with_robot(root, cfg), assets)
    clearance = max(cfg.robot_radius, _WAREHOUSE_CLEARANCE_M)
    layout = Layout(
        seed=0 if seed is None else seed,
        width=width,
        depth=depth,
        boxes=boxes,
        lights=tuple(
            Light(model.light_pos[index], model.light_dir[index], model.light_diffuse[index])
            for index in range(model.nlight)
        ),
        grid_resolution=cfg.grid_resolution,
        robot_radius=clearance,
        occupied=occupied_grid(width, depth, cfg.grid_resolution, clearance, boxes),
        min_path_length=required_path_length(cfg),
        static_prop_geoms=static_prop_geoms,
        dynamic_actors=dynamic_actors,
    )
    validate_layout(layout)
    return layout, model


def build_scene(seed: int, cfg: SimConfig) -> tuple[Layout, mujoco.MjModel]:
    """加载小型仓库布局与 MJCF 模型；非随机化场景按 cfg 缓存，随机化场景按 seed 确定性生成。"""
    assert cfg.scene == "small_warehouse"
    if not cfg.randomize_scene:
        template, model = _warehouse_template(cfg)
        return replace(template, seed=seed), model
    return _compile_scene(cfg, seed)


@cache
def _warehouse_template(cfg: SimConfig) -> tuple[Layout, mujoco.MjModel]:
    """静态默认仓库模型与布局只随 cfg 变化，按 cfg 缓存避免逐 episode 重复解压与编译。"""
    return _compile_scene(cfg, seed=None)
