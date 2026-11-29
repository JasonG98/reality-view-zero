"""配置系统：frozen dataclass + YAML 加载 + ``a.b.c=value`` 覆盖（ARCH §5.1、§6）。"""

import dataclasses
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

# YAML 解析结果的递归类型，避免 Any。
YamlValue = None | bool | int | float | str | list["YamlValue"] | dict[str, "YamlValue"]
SCHEMA_VERSION_V2 = 2
SCHEMA_VERSION_V3 = 3
SCHEMA_VERSION = SCHEMA_VERSION_V3
SUPPORTED_SCHEMA_VERSIONS = (SCHEMA_VERSION_V2, SCHEMA_VERSION_V3)
SceneName = Literal["small_warehouse"]
DroneMode = Literal["rear", "free_360"]
PropStyleSet = Literal["in_dist", "ood"]
MeanFlowVariant = Literal["pmf", "emf"]
LrScheduleName = Literal["constant", "cosine"]
LoraBaseStage = Literal["meanflow", "fm_rec"]
SplitName = Literal["train", "val", "test"]
StageName = Literal["regress", "fm", "fm_rec", "meanflow", "lora"]
GENERATOR_STAGES: tuple[StageName, ...] = ("fm", "fm_rec", "meanflow", "lora")
BenchKind = Literal["auto", "fm", "meanflow"]
AblationMode = Literal["none", "no_pose", "no_time", "drop_1cam", "drop_2cam"]


@dataclass(frozen=True)
class SimConfig:
    """仿真与渲染；角度在配置边界用度（SPEC §2.1）。"""

    robot_res: int = 128  # 小车相机分辨率（正方形）
    drone_res: int = 128  # 无人机相机分辨率（正方形）
    fovy_deg: float = 90.0  # 前后固定相机与自由相机的垂直 FOV
    robot_side_fovy_deg: float = 120.0  # 左右侧方相机广角垂直 FOV
    robot_side_down_deg: float = 15.0  # 左右侧方相机下倾角
    dt: float = 0.1  # 步长，秒（初值）
    steps: int = 40  # 每 episode 步数（初值，D1）
    n_drones: int = 3  # 每步无人机相机数 M（FR-SIM-6）
    grid_resolution: float = 0.25
    robot_radius: float = 0.35
    robot_speed: float = 0.5  # 米/秒；路径按弧长匀速采样
    drone_distance_min: float = 1.4
    drone_distance_max: float = 2.2
    drone_height_min: float = 0.3
    drone_height_max: float = 1.5
    drone_elevation_min_deg: float = -30.0
    drone_elevation_max_deg: float = -15.0
    max_resamples: int = 100
    scene: SceneName = "small_warehouse"
    randomize_scene: bool = False  # M9 按 seed 注入随机静态障碍与动态物体
    num_static_props: int = 0  # M9 静态随机障碍数量
    num_dynamic_actors: int = 0  # M9 运动学动态物体数量
    randomize_appearance: bool = False  # M9 光照与材质随机扰动
    prop_style_set: PropStyleSet = "in_dist"  # M9 区分训练集 in_dist 与测试集 ood 外观/运动分布
    record_fg_mask: bool = False  # M9 显式开启 MuJoCo 原生分割前景掩码录制
    drone_mode: DroneMode = "rear"  # M10 机位模式：rear（严格正后方）或 free_360（360° 三象限自由机位）
    drone_orbit_speed_max_deg_s: float = 25.0  # M10 free_360 模式下无人机最大绕飞角速度（度/秒）

    def __post_init__(self) -> None:
        if self.robot_res <= 0 or self.drone_res <= 0 or self.steps <= 0 or self.n_drones <= 0:
            raise ValueError("分辨率、步数和无人机数必须为正整数")
        if not 0.0 < self.fovy_deg < 180.0 or self.dt <= 0.0:
            raise ValueError("fovy_deg 必须在 (0, 180) 内，dt 必须为正")
        if not 0.0 < self.robot_side_fovy_deg < 180.0:
            raise ValueError("robot_side_fovy_deg 必须在 (0, 180) 内")
        if not 0.0 <= self.robot_side_down_deg < 90.0:
            raise ValueError("robot_side_down_deg 必须在 [0, 90) 内")
        if self.grid_resolution <= 0.0 or self.robot_radius <= 0.0 or self.robot_speed <= 0.0:
            raise ValueError("栅格分辨率、机器人半径和速度必须为正")
        if not 0.0 < self.drone_distance_min <= self.drone_distance_max:
            raise ValueError("无人机距离范围无效")
        if not 0.0 < self.drone_height_min <= self.drone_height_max:
            raise ValueError("无人机高度范围无效")
        if not -90.0 < self.drone_elevation_min_deg <= self.drone_elevation_max_deg < 90.0:
            raise ValueError("无人机俯仰角范围无效")
        if self.max_resamples <= 0:
            raise ValueError("max_resamples 必须为正整数")
        if self.scene not in get_args(SceneName):
            raise ValueError(f"未知场景：{self.scene}")
        if self.num_static_props < 0 or self.num_dynamic_actors < 0:
            raise ValueError("sim.num_static_props 与 sim.num_dynamic_actors 必须非负")
        if self.prop_style_set not in get_args(PropStyleSet):
            raise ValueError(f"未知物体外观集合：{self.prop_style_set}")
        if self.drone_mode not in get_args(DroneMode):
            raise ValueError(f"未知无人机机位模式：{self.drone_mode}")
        if self.drone_orbit_speed_max_deg_s < 0.0:
            raise ValueError("sim.drone_orbit_speed_max_deg_s 必须非负")


@dataclass(frozen=True)
class DataConfig:
    raw_dir: str = "data/raw"
    feats_dir: str = "data/feats"
    max_cached_episodes: int = 512
    ctx_offsets: list[int] = field(default_factory=lambda: [-1, 0])  # M9 多尺度历史上下文偏移

    def __post_init__(self) -> None:
        if self.max_cached_episodes <= 0:
            raise ValueError("data.max_cached_episodes 必须为正整数")
        if len(self.ctx_offsets) < 2:
            raise ValueError("data.ctx_offsets 至少包含 2 个时刻偏移")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in self.ctx_offsets):
            raise ValueError(f"data.ctx_offsets 必须全为整数：{self.ctx_offsets}")
        if self.ctx_offsets[-1] != 0 or any(v >= 0 for v in self.ctx_offsets[:-1]):
            raise ValueError(f"data.ctx_offsets 末项必须为 0 且前项必须严格小于 0：{self.ctx_offsets}")
        if any(left >= right for left, right in zip(self.ctx_offsets, self.ctx_offsets[1:], strict=False)):
            raise ValueError(f"data.ctx_offsets 必须严格递增：{self.ctx_offsets}")


@dataclass(frozen=True)
class EncoderConfig:
    # DINOv3-B（patch16）；HF id 放配置不写死，可用性由 doctor --download 验证。
    id: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    res: int = 128  # 编码器输入分辨率（SPEC §5.1）
    pool_2x2: bool = False  # 可选 2×2 平均池化（SPEC §5.1）

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("encoder.id 不能为空")
        if self.res <= 0:
            raise ValueError("encoder.res 必须为正整数")


@dataclass(frozen=True)
class ModelConfig:
    dim: int = 512
    depth: int = 12
    heads: int = 8
    patch: int = 8
    p_drop: float = 0.15  # 相机丢弃概率（SPEC §5.3 初值）
    hourglass_shallow: int = 0  # v2-M8 纯像素空间 Hourglass 浅层高分块数（0 表示扁平 DiT）

    def __post_init__(self) -> None:
        if self.dim <= 0 or self.depth <= 0 or self.heads <= 0 or self.patch <= 0:
            raise ValueError("model.dim/depth/heads/patch 必须为正整数")
        if self.dim % self.heads != 0:
            raise ValueError("model.dim 必须能被 model.heads 整除")
        if not 0.0 <= self.p_drop < 1.0:
            raise ValueError("model.p_drop 必须在 [0, 1) 内")
        if self.hourglass_shallow < 0 or 2 * self.hourglass_shallow >= self.depth:
            raise ValueError("model.hourglass_shallow 须满足 0 <= 2 * hourglass_shallow < depth")


@dataclass(frozen=True)
class TrainConfig:
    batch: int = 32
    lr: float = 1e-4  # 初值，首次实测后可修订
    ema: float = 0.999  # FR-TRN-3 初值
    seed: int = 0
    steps: int = 1000
    log_every: int = 50
    save_every: int = 500
    lpips_weight: float = 0.2  # 感知损失权重 λ（SPEC §6.1）
    num_workers: int = 0
    prev_noise_max: float = 0.7  # M4 fm_rec 训练时上一步图像加噪强度上限（初值）
    p_drop_prev: float = 0.2  # M4 fm_rec 训练时随机丢弃 prev 条件的概率（对齐首步与防捷径）
    meanflow_variant: MeanFlowVariant = "pmf"  # M5 MeanFlow 变体：pmf（JVP）或 emf（免 JVP，SPEC §6.2）
    meanflow_flow_ratio: float = 0.5  # M5 r == t（标准 Flow Matching）样本比例（初值）
    meanflow_t_eps: float = 0.05  # M5 起点时刻 t 上界边距（t <= 1 - t_eps），防止 1/(1-t) 数值奇异
    meanflow_emf_alpha: float = 0.5  # M5 EMF 半群欧拉分割比例 s = t + alpha * (r - t) ∈ (t, r)
    meanflow_adaptive_p: float = 1.0  # M5 自适应损失权重指数 p ∈ [0, 1]，抑制高频 JVP 离群尖峰
    meanflow_adaptive_c: float = 0.05  # M5 自适应权重尺度常数 c > 0，使正常误差权重保持约 1.0
    meanflow_use_prev: bool = False  # M5 meanflow 是否启用时间递归（默认 False 公平对标 fm 50 步）
    lr_schedule: LrScheduleName = "constant"  # 学习率调度：constant 或 cosine
    warmup_steps: int = 0  # 线性预热步数
    min_lr_ratio: float = 0.1  # cosine 退火最低学习率相对基础 lr 的比例
    lora_r: int = 8  # M6 LoRA 秩
    lora_alpha: int = 16  # M6 LoRA 缩放系数
    lora_encoder_lr: float = 2e-5  # M6 编码器 LoRA 学习率（低于生成器，SPEC §6.3）
    lora_base_stage: LoraBaseStage = "meanflow"  # M6 联合训练底座损失（meanflow 或 fm_rec）
    lora_grad_prev_frame: bool = False  # M6 默认仅对当前帧 t 保留编码器梯度，t-1 帧 stop-grad 控显存
    lora_grad_checkpointing: bool = True  # M6 编码器梯度检查点，保障 16G 显存安全
    aux_cross_cam_weight: float = 0.0  # M6 跨相机特征预测辅助损失权重（默认 0 关闭）
    aux_cross_cam_dim: int = 256  # M6 跨相机预测头隐藏维度
    aux_cross_cam_depth: int = 2  # M6 跨相机预测头层数
    aux_cross_cam_heads: int = 4  # M6 跨相机预测头注意力头数
    ablation_no_pose: bool = False  # M7 训练期去位姿消融：将 Plücker 射线置零
    ablation_no_time: bool = False  # M7 训练期去时间消融：用当前步 t 覆盖 t-1 上下文
    grad_accum_steps: int = 1  # M8 梯度累积微批数（256×256 用 batch=16 × 2 保持等效 32）
    p_drop_end: float | None = None  # M8 可选相机丢弃率余弦退火末值（SPEC §13.1-3）
    self_forcing_prob: float = 0.0  # M10 在线自回归滚动替代 teacher-forcing 的比例
    self_forcing_rollout_len: int = 4  # M10 Self-Forcing 滚动窗口总长度 L >= 2
    self_forcing_sample_steps: int = 2  # M10 Self-Forcing 在线生成前步预测所用采样步数
    temporal_diff_weight: float = 0.0  # M10 相邻帧预测差分对齐真值差分的 L1 损失权重

    def __post_init__(self) -> None:
        if self.batch <= 0 or self.steps <= 0 or self.log_every <= 0 or self.save_every <= 0:
            raise ValueError("train.batch/steps/log_every/save_every 必须为正整数")
        if self.lr <= 0.0:
            raise ValueError("train.lr 必须为正数")
        if not 0.0 <= self.ema < 1.0:
            raise ValueError("train.ema 必须在 [0, 1) 内")
        if self.lpips_weight < 0.0:
            raise ValueError("train.lpips_weight 必须非负")
        if self.num_workers < 0:
            raise ValueError("train.num_workers 必须非负")
        if not 0.0 <= self.prev_noise_max <= 1.0:
            raise ValueError("train.prev_noise_max 必须在 [0, 1] 内")
        if not 0.0 <= self.p_drop_prev < 1.0:
            raise ValueError("train.p_drop_prev 必须在 [0, 1) 内")
        if self.meanflow_variant not in get_args(MeanFlowVariant):
            raise ValueError(f"train.meanflow_variant 必须为 pmf 或 emf：{self.meanflow_variant!r}")
        if not 0.0 <= self.meanflow_flow_ratio < 1.0:
            raise ValueError("train.meanflow_flow_ratio 必须在 [0, 1) 内")
        if not 0.0 < self.meanflow_t_eps < 0.5:
            raise ValueError("train.meanflow_t_eps 必须在 (0, 0.5) 内")
        if not 0.0 < self.meanflow_emf_alpha < 1.0:
            raise ValueError("train.meanflow_emf_alpha 必须在 (0, 1) 内")
        if not 0.0 <= self.meanflow_adaptive_p <= 1.0:
            raise ValueError("train.meanflow_adaptive_p 必须在 [0, 1] 内")
        if self.meanflow_adaptive_c <= 0.0:
            raise ValueError("train.meanflow_adaptive_c 必须为正数")
        if not isinstance(self.meanflow_use_prev, bool):
            raise ValueError(f"train.meanflow_use_prev 必须为布尔值：{self.meanflow_use_prev!r}")
        if self.lr_schedule not in get_args(LrScheduleName):
            raise ValueError(f"train.lr_schedule 必须为 constant 或 cosine：{self.lr_schedule!r}")
        if self.warmup_steps < 0:
            raise ValueError("train.warmup_steps 必须非负")
        if not 0.0 < self.min_lr_ratio <= 1.0:
            raise ValueError("train.min_lr_ratio 必须在 (0, 1] 内")
        if self.lora_r <= 0 or self.lora_alpha <= 0:
            raise ValueError("train.lora_r 与 train.lora_alpha 必须为正整数")
        if self.lora_encoder_lr <= 0.0:
            raise ValueError("train.lora_encoder_lr 必须为正数")
        if self.lora_base_stage not in get_args(LoraBaseStage):
            raise ValueError(f"train.lora_base_stage 必须为 meanflow 或 fm_rec：{self.lora_base_stage!r}")
        if not isinstance(self.lora_grad_prev_frame, bool) or not isinstance(self.lora_grad_checkpointing, bool):
            raise ValueError("train.lora_grad_prev_frame 与 train.lora_grad_checkpointing 必须为布尔值")
        if self.aux_cross_cam_weight < 0.0:
            raise ValueError("train.aux_cross_cam_weight 必须非负")
        if self.aux_cross_cam_dim <= 0 or self.aux_cross_cam_depth <= 0 or self.aux_cross_cam_heads <= 0:
            raise ValueError("train.aux_cross_cam_dim/depth/heads 必须为正整数")
        if self.aux_cross_cam_dim % self.aux_cross_cam_heads != 0:
            raise ValueError("train.aux_cross_cam_dim 必须能被 train.aux_cross_cam_heads 整除")
        if not isinstance(self.ablation_no_pose, bool) or not isinstance(self.ablation_no_time, bool):
            raise ValueError("train.ablation_no_pose 与 train.ablation_no_time 必须为布尔值")
        if self.grad_accum_steps <= 0:
            raise ValueError("train.grad_accum_steps 必须为正整数")
        if self.p_drop_end is not None and not 0.0 <= self.p_drop_end < 1.0:
            raise ValueError("train.p_drop_end 必须为 None 或在 [0, 1) 内")
        if not 0.0 <= self.self_forcing_prob <= 1.0:
            raise ValueError("train.self_forcing_prob 必须在 [0, 1] 内")
        if self.self_forcing_rollout_len < 2:
            raise ValueError("train.self_forcing_rollout_len 必须 >= 2")
        if self.self_forcing_sample_steps < 1:
            raise ValueError("train.self_forcing_sample_steps 必须 >= 1")
        if self.temporal_diff_weight < 0.0:
            raise ValueError("train.temporal_diff_weight 必须非负")


@dataclass(frozen=True)
class EvalConfig:
    steps: list[int] = field(default_factory=lambda: [1, 2, 4, 50])
    warmup: int = 10  # SPEC §7.5
    iters: int = 50
    rollout_steps: int = 10  # SPEC §7.4 默认滚动推理步数 K=10
    prev_noise_infer: float = 0.15  # M4 滚动推理时对自身上一步预测施加的噪声强度（初值）

    def __post_init__(self) -> None:
        if not self.steps or any(isinstance(s, bool) or not isinstance(s, int) or s <= 0 for s in self.steps):
            raise ValueError("eval.steps 必须为非空正整数列表")
        if self.warmup < 0 or self.iters <= 0:
            raise ValueError("eval.warmup 必须非负，eval.iters 必须为正整数")
        if self.rollout_steps <= 0:
            raise ValueError("eval.rollout_steps 必须为正整数")
        if not 0.0 <= self.prev_noise_infer <= 1.0:
            raise ValueError("eval.prev_noise_infer 必须在 [0, 1] 内")


@dataclass(frozen=True)
class Config:
    sim: SimConfig = field(default_factory=SimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


T = TypeVar("T")


def _is_optional_float(target: object) -> bool:
    if target is float:
        return True
    if get_origin(target) in (types.UnionType, Union):
        args = set(get_args(target))
        return args == {float, type(None)}
    return False


def _build(cls: type[T], raw: Mapping[str, YamlValue]) -> T:
    """按 dataclass 字段递归构造，未知字段直接报错。"""
    hints = get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"{cls.__name__} 存在未知配置字段：{', '.join(unknown)}")
    kwargs: dict[str, YamlValue] = {}
    for name, value in raw.items():
        target = hints[name]
        if dataclasses.is_dataclass(target):
            if not isinstance(value, Mapping):
                raise ValueError(f"配置段 {cls.__name__}.{name} 应为映射，实际为 {type(value).__name__}")
            kwargs[name] = _build(target, value)
        elif _is_optional_float(target):
            if value is None and target is not float:
                kwargs[name] = None
            elif isinstance(value, bool) or not isinstance(value, int | float | str):
                raise ValueError(f"配置项 {cls.__name__}.{name} 应为浮点数，实际为 {value!r}")
            else:
                try:
                    kwargs[name] = float(value)
                except ValueError as exc:
                    raise ValueError(f"配置项 {cls.__name__}.{name} 应为浮点数，实际为 {value!r}") from exc
        else:
            kwargs[name] = value
    return cls(**kwargs)  # type: ignore[arg-type]  # kwargs 已由字段名与 hints 过滤


def _apply_override(raw: dict[str, YamlValue], item: str) -> None:
    key, sep, text = item.partition("=")
    if not sep or not key:
        raise ValueError(f"覆盖格式应为 a.b.c=value：{item!r}")
    parts = key.split(".")
    node = raw
    for part in parts[:-1]:
        if part not in node:
            node[part] = {}
        child = node[part]
        if not isinstance(child, dict):
            raise ValueError(f"覆盖路径 {key!r} 经过非映射字段 {part!r}")
        node = child
    node[parts[-1]] = yaml.safe_load(text)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """读 YAML 并应用覆盖；path 为 None 时返回全默认配置。"""
    raw: dict[str, YamlValue] = {}
    if path is not None:
        loaded: YamlValue = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"配置文件顶层应为映射：{path}")
        raw = loaded
    for item in overrides or []:
        _apply_override(raw, item)
    return _build(Config, raw)


def dump_config(cfg: Config) -> str:
    """把配置序列化为 YAML 快照文本（ARCH §6）。"""
    return yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False, allow_unicode=True)
