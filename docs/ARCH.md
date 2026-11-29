# ARCH.md — reality-view-zero 架构

> 配套：SPEC.md（做什么）、AGENTS.md（怎么协作）。本文回答"代码怎么组织、模块之间怎么说话"。
> 约定：所有接口名是**建议签名**，实现时允许微调，但模块边界与依赖规则（§3）不得破坏。改动请同步更新本文。

---

## 1. 设计原则

1. **简洁**：一个包、少量模块、最小依赖；不预建空文件，不做过度抽象。
2. **单向依赖**：仿真 → 数据 → 模型 → 训练 → 评估，无回边。
3. **仿真与深度学习解耦**：`rvz.sim` 不导入 torch，只通过 npz 文件把数据交给下游。
4. **缓存优先**：编码器冻结时特征离线缓存；训练只读缓存。
5. **显式 schema**：episode 文件、特征缓存、checkpoint 都有版本和校验，坏数据尽早失败。
6. **一套代码，两套配置**：Mac 与 Linux 的差异只写在 YAML 里，不写在代码分支里。

---

## 2. 项目布局（uv + src-layout）

```
reality-view-zero/
├── pyproject.toml
├── uv.lock
├── .python-version              # 3.11
├── .gitignore                   # data/ runs/ .venv/ __pycache__/
├── README.md
├── AGENTS.md
├── docs/
│   ├── SPEC.md
│   └── ARCH.md
├── configs/
│   ├── mac_debug.yaml
│   ├── linux_main.yaml
│   └── viewer.yaml
├── src/
│   └── rvz/
│       ├── __init__.py
│       ├── cli.py               # 子命令入口（tyro）
│       ├── config.py            # frozen dataclass 配置 + YAML 加载 + --set 覆盖
│       ├── device.py            # 设备/精度/随机种子/同步
│       ├── geometry.py          # 位姿、相机约定转换、重投影（纯 numpy）
│       ├── doctor.py            # M0 可行性检查
│       ├── viewer/              # 实时交互预览子包（Tk 桌面端 / Web 端 / 无头压测）
│       │   ├── __init__.py      # 仅重导出 session（tk/web 后端由 CLI 按需导入）
│       │   ├── session.py       # LiveInferenceSession、对比快照与无头压测
│       │   ├── tk.py            # Tk 桌面预览窗口
│       │   ├── web.py           # FastAPI + WebSocket 浏览器端预览后端
│       │   ├── static/          # Web 端零构建前端静态文件（index.html/style.css/app.js）
│       │   └── viewer.yaml      # 指向 configs/viewer.yaml 的软链接，随包分发
│       ├── sim/                 # 不得导入 torch
│       │   ├── __init__.py
│       │   ├── layout.py        # 仓库包围盒布局、空闲栅格、平滑 A*
│       │   ├── scene.py         # 小型仓库资产加载和车体组装
│       │   ├── assets/          # 离线仓库资产与授权说明
│       │   ├── rig.py           # 小车相机、无人机自由相机、轨迹
│       │   └── record.py        # episode 录制与多进程生成 → npz
│       ├── data/
│       │   ├── __init__.py
│       │   ├── schema.py        # 字段/形状常量、validate_episode
│       │   ├── viz.py           # episode 接触表与位姿重投影检查图
│       │   ├── features.py      # 编码器特征缓存（含 manifest）
│       │   └── dataset.py       # torch Dataset、采样、Sample 结构
│       ├── models/
│       │   ├── __init__.py
│       │   ├── encoder.py       # 冻结 DINOv3（可选 LoRA 在线编码、disable_adapter 教师输出与梯度检查点）
│       │   ├── aux.py           # M6 跨相机自监督特征预测头（CrossCamPredictor）
│       │   ├── regress.py       # M2 直接回归基线（无生成模型）
│       │   ├── rays.py          # Plücker 射线嵌入（torch）
│       │   ├── generator.py     # DiT 生成器（x-prediction）
│       │   └── sampler.py       # flow matching / MeanFlow 采样
│       ├── train/
│       │   ├── __init__.py
│       │   ├── losses.py        # 各阶段损失（含 pMF/EMF 与 M6 aux_cross_cam）
│       │   └── loop.py          # 训练循环、LR 调度、checkpoint、EMA（含 LoRA）、日志
│       └── evaluate/            # 注意不叫 eval（避免遮蔽内建）
│           ├── __init__.py
│           ├── buckets.py       # M7 统计汇总与 SPEC §7.3 四维分桶
│           ├── metrics.py       # LPIPS/PSNR/SSIM、基线、消融与单步/多步 checkpoint 评估
│           ├── rollout.py       # M4/M7 自回归滚动漂移、丢相机压力与时序闪烁评估
│           ├── bench.py         # M5/Phase 0 端到端（含在线编码器）延迟与峰值显存基准
│           ├── charts.py        # M7 纯 Pillow 图表（漂移曲线、对数帕累托图、定性对比矩阵）
│           └── report.py        # 单样例/滚动条带采样与 M7 build_report 综合汇总
├── tests/
│   ├── fakes.py                 # 离线假编码器与合成 episode 构造器
│   ├── test_geometry.py
│   ├── test_layout.py
│   ├── test_schema.py
│   ├── test_record.py
│   ├── test_viz.py
│   ├── test_encoder.py
│   ├── test_features_dataset.py
│   ├── test_metrics_and_regress.py
│   ├── test_rays.py
│   ├── test_generator.py
│   ├── test_meanflow.py         # M5 pMF/EMF、少步采样、LR 调度与端到端 bench 测试
│   ├── test_lora_stage.py       # M6 LoRA 联合训练、aux_cross_cam 与编码器冻结等价性测试
│   ├── test_buckets_and_report.py  # M7 四维分桶、时序闪烁、消融与 rvz report 汇总测试
│   └── test_pipeline_tiny.py    # 端到端小集成
├── data/                        # gitignore：raw/ feats/
└── runs/                        # gitignore：日志、checkpoint、报告
```

- 文件**按里程碑需要时再创建**（对应关系见 SPEC §11.2）。
- 不设 `scripts/`、`notebooks/`；一切入口走 `rvz <子命令>`。

### 2.1 `pyproject.toml` 关键片段

先用 `uv init --package rvz` 生成骨架（src-layout、构建后端以 uv 实际生成为准），再按下面补充：

```toml
[project]
name = "reality-view-zero"
version = "0.1.0"
description = "Multi-view robot cameras -> drone-view generation (pixel-space MeanFlow) in MuJoCo"
readme = "README.md"
requires-python = ">=3.11,<3.16"
dependencies = [
  "numpy",
  "mujoco",
  "torch>=2.7",          # Blackwell(sm_120) 需要 PyTorch>=2.7 且 CUDA>=12.8 构建
  "torchvision",
  "transformers",
  "peft",
  "lpips",
  "einops",
  "pillow",
  "pyyaml",
  "tqdm",
  "tyro",
]

[project.scripts]
rvz = "rvz.cli:main"

[dependency-groups]
dev = ["pytest", "ruff"]

[build-system]
requires = ["uv_build>=0.13.10,<0.14"]
build-backend = "uv_build"

[tool.uv.build-backend]
# 发布名与导入包名不同，显式指定 src/rvz。
module-name = "rvz"

# 默认 PyPI 与 PyTorch 均走南京大学镜像；macOS 的 torch 用默认索引（带 MPS 的 arm64 轮子）
[[tool.uv.index]]
name = "nju-pypi"
url = "https://mirrors.nju.edu.cn/pypi/web/simple"
default = true

# Linux 走 CUDA 12.8 的 PyTorch 构建（Blackwell sm_120 需要）
[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://mirrors.nju.edu.cn/pytorch/whl/cu128"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]
torchvision = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]

# 让 uv.lock 同时覆盖两个目标平台
[tool.uv]
required-environments = [
  "sys_platform == 'darwin' and platform_machine == 'arm64'",
  "sys_platform == 'linux' and platform_machine == 'x86_64'",
]

[tool.ruff]
line-length = 120
target-version = "py311"
src = ["src", "tests"]
extend-exclude = ["data", "runs"]

[tool.ruff.lint]
select = ["E", "W", "F", "I", "UP", "B", "C4", "SIM", "RUF"]
# 中文文档与输出使用全角标点，关闭 RUF001–003 的同形字歧义检查。
ignore = ["RUF001", "RUF002", "RUF003"]

[tool.ruff.format]
docstring-code-format = true

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers --strict-config"
markers = ["slow: 耗时测试", "gpu: 需要 CUDA 或 MPS"]
```

- `uv_build` 版本范围采用 uv 官方构建后端文档建议；发布名 `reality-view-zero` 与导入包名 `rvz` 不同，因此必须保留 `module-name = "rvz"`。
- 这套"平台标记 + explicit 索引"的写法是 uv 官方 PyTorch 集成指南的常见做法；`required-environments` 是我在实际项目里见到的写法，**以 `uv lock` 能否通过为准**（未核实）。
- 常用命令：`uv sync`（装依赖，含 dev 组）、`uv run rvz doctor`、`uv run pytest -m "not slow and not gpu"`、`uv run ruff check . && uv run ruff format --check .`。
- 数据与 checkpoint 不进版本库；`uv.lock` 要提交。

---

## 3. 分层与依赖规则

```
            ┌────────────── cli.py ──────────────┐
            ▼              ▼            ▼        ▼
         doctor      evaluate ◄──── train ──► models
                         │             │         │
                         └──────► data ◄─────────┘
                                   ▲
                                   │ (只读 npz / npy 文件)
                                  sim
        叶子模块（任何人都可导入）：config  device  geometry
```

**硬规则**
1. `sim` 只依赖 `config`、`geometry`、`numpy`、`mujoco`；**禁止导入 `torch`、`data`、`models`**。
2. `data` 依赖 `config`、`geometry`、`schema`；只在 `features.py` 与 `dataset.py` 中使用 torch；通过**文件**接收 `sim` 的输出，不直接调用 `sim`。
3. `models` 不依赖 `data`、`train`、`evaluate`；它只认张量。
4. `train` 与 `evaluate` 可依赖 `models`、`data`；二者互不依赖，共享的指标函数放 `evaluate.metrics`，`train` 需要的 LPIPS 通过 `train.losses` 自行引用 `lpips` 包。
5. `cli` 是唯一允许依赖所有模块的地方，且只做参数解析与调度，不含业务逻辑。
6. 叶子模块 `config`、`device`、`geometry` 不得反向依赖其他业务模块。

这样 `sim` 可以单独在**另一个只装了 numpy + mujoco 的环境**里运行（例如以后接 RoboCasa 适配器），产物通过 npz 交换。

---

## 4. 数据流与产物

```
 seed ──► sim.layout ──► sim.scene(MJCF) ──► sim.rig ──► sim.record
                                                            │
                                    data/raw/ep_XXXXXX.npz  ▼   (schema v2)
                                                 data.schema.validate_episode
                                                            │
                          models.encoder (冻结) ─► data/feats/{enc}_{res}/ep_XXXXXX.npy + manifest.json
                                                            │
                         data.dataset ──► Sample ──► models.generator ◄─ models.rays
                                                            │
                                      train.loop ──► runs/<name>/{config.yaml, log.jsonl, ckpt/, samples/}
                                                            │
                           evaluate ◄──────────────────────┘──► runs/<name>/report.json + 图
```

| 产物 | 路径 | 来源 | 版本控制 |
|---|---|---|---|
| episode | `data/raw/ep_{seed:06d}.npz` | `gen-data` | 否 |
| 特征缓存 | `data/feats/{encoder_id}_{res}/` | `cache-feats` | 否 |
| 运行目录 | `runs/<name>/` | `train`/`eval`/`bench` | 否 |
| 配置快照 | `runs/<name>/config.yaml` | 每次运行自动写 | 否 |

---

## 5. 模块职责与关键接口

### 5.1 叶子模块

**`config.py`**
- 用 `@dataclass(frozen=True)` 定义 `SimConfig`、`DataConfig`、`EncoderConfig`、`ModelConfig`、`TrainConfig`、`EvalConfig`，顶层 `Config` 聚合。
- `load_config(path, overrides: list[str]) -> Config`：读 YAML，应用 `a.b.c=value` 覆盖；未知字段直接报错。
- 不引入 Hydra/OmegaConf。

**`device.py`**
```python
def get_device() -> torch.device            # cuda > mps > cpu
def autocast_ctx(device) -> ContextManager  # cuda: bf16；其他: 空上下文（fp32）
def seed_everything(seed: int) -> None
def sync(device) -> None                    # 计时前后同步
def reset_peak_memory(device) -> None       # CUDA 峰值显存计数清零
def peak_memory_mb(device) -> float | None  # CUDA 峰值已分配显存（MiB）；非 CUDA 返回 None
def device_name(device) -> str              # 可读加速器/CPU 型号名
```
- 其他模块**不得**出现 `.cuda()`、`"cuda"` 字面量。

**`geometry.py`**（纯 numpy）
```python
GL_TO_CV = np.diag([1, -1, -1, 1]).astype(np.float32)      # 唯一的约定转换点
CAM_ORDER = ("front", "left", "right", "back")            # sim/data 共享，避免反向依赖
SIDE_CAMERAS = ("left", "right")                         # 独立广角与下倾参数
MARKER_LOCAL = (0.20, 0.0, 0.18)                          # 车体朝向标记的 Base 系位置
def gl_cam_to_cv_pose(pos, forward, up) -> np.ndarray       # -> T_W_Ccv (4,4)
def invert(T) -> np.ndarray
def relative(T_W_a, T_W_b) -> np.ndarray                    # T_a_b
def marker_world(T_W_B) -> np.ndarray                       # 朝向标记世界坐标 (3,)
def intrinsics_from_fovy(fovy_deg, width, height) -> np.ndarray
def project(K, T_C_W, pts_W) -> tuple[np.ndarray, np.ndarray]  # (uv, depth)
def scale_K(K, sx, sy) -> np.ndarray
```

**`doctor.py`**（M0）
- `run_doctor(cfg: Config, download: bool = False) -> dict`：逐项检查 SPEC §12.2，写 `runs/doctor_<platform>.json` 与 `runs/gates/G0_<platform>.json`。DINOv3 默认用本地随机初始化小模型离线验证（真实权重推迟到 M2）；lpips 在 VGG 权重未缓存时需 `--download` 启用下载验证。
- 相机检查在 **GL 约定内闭环**：投影公式与 MuJoCo 官方 tutorial 的 `compute_camera_matrix` 一致，不引入 GL→CV 转换，因此 M0 不需要提前创建 `geometry.py`。
- 跨平台像素对比：各平台写 `runs/doctor_assets/ref_<platform>.npz`（固定场景固定位姿），发现另一平台参考文件时自动报告差异量级。

### 5.2 `sim`（无 torch）

```python
# layout.py
@dataclass
class Layout: ...                                   # 仓库包围盒/灯光 + 空闲栅格
def validate_layout(layout: Layout) -> None         # 几何有效性、空闲栅格一致性与可导航性
def required_path_length(cfg: SimConfig) -> float   # 走完 steps 步的最短路径长度
def plan_path(layout: Layout, rng) -> np.ndarray    # 8 邻接 A* + 视线剪枝 + 圆角平滑路径，(K,2) 米

# scene.py
def build_scene(seed: int, cfg: SimConfig) -> tuple[Layout, mujoco.MjModel]  # 加载 small_warehouse 并按 cfg 缓存

# rig.py
def robot_poses(path, n_steps, dt, speed) -> np.ndarray       # (T,4,4) T_W_B，按定步弦长匀速采样与平滑切线朝向
def drone_trajectories(rng, layout, robot_poses, cfg) -> list[DroneTraj]
def read_gl_camera(renderer) -> tuple[pos, forward, up]      # 读取单目实际使用的双目平均相机

# record.py
def marker_centroid(image: np.ndarray, expected_uv: np.ndarray, marker_radius_px: float = 0.0) -> np.ndarray | None
def generate_episode(seed: int, cfg: SimConfig) -> dict[str, np.ndarray | str]
def generate_many(seeds, cfg, out_dir, workers: int) -> None   # 多进程，逐 episode 落盘
def live_camera_frames(seed: int, cfg: SimConfig, drone_index: int = 0) -> Generator[tuple[np.ndarray, np.ndarray], None, None]
```
要点：
- 全仓库统一使用 `small_warehouse`：从包内归档加载发布方的仓库网格、贴图和物件位置。物件包围盒用于导航栅格、弹簧臂和机位检查，可见性射线只查询显示的网格，并为正后方跟随机位留出规划余量。
- 场景组装带倒角的车壳、轮组、灯标和 4 路固定相机。离屏缓冲覆盖实际渲染尺寸，较近的裁剪面保留广角相机下方的地面。
- 小车每步：设位姿 → `mj_forward` → 渲染 4 路 → 对每台无人机设自由相机 → `update_scene` → 渲染 → 读出 GL 相机位姿 → `gl_cam_to_cv_pose`。
- 小车前后相机使用 `fovy_deg`；左右相机使用 `robot_side_fovy_deg=120`、`robot_side_down_deg=15`，MJCF 中直接设置相机 XY 轴实现无滚转下倾，4 路内参分别写入 `K_robot`。
- `rig` 生成严格正后方的近低机位轨迹。`record` 先用射线计算机位前方的安全距离，通过双向限幅平滑缩短弹簧臂，再从单目实际使用的双目平均 GL 相机读取位姿。遮挡物通过 `mj_ray` 找出，仅在当前无人机画面用 geom group 隐藏，随后立即恢复模型分组。录制与预览逐帧校验几何、灯标质心和重投影误差有限性，任一步失败时整段重采样。
- 无人机相机位置检查（不在几何体内、小车在视野内）使用 `Layout` 里的几何体 AABB，不依赖物理引擎碰撞。
- 重采样有最大次数，超出抛异常；实际次数、发光标记重投影误差以及轻量诊断统计 `diagnostics`（`max_step_yaw_deg`、`total_yaw_change_deg`、弹簧臂缩短步数与最小跟随距离、遮挡物隐藏步数与总隐藏几何体数）记录在 `meta_json` 中，不改 npz 数组字段，不升 `SCHEMA_VERSION`。`plan_path` 在起点段同时检查正后方间隙，避免低机位跟拍首步贴墙出视野。
- `viewer/session.py` 的 `LiveInferenceSession` 逐步消费 `InteractiveSimLoop` 给出的同一时刻小车 RGB `(4,H,W,3)` 与无人机 RGB `(Hd,Wd,3)`，维护滚动历史并做在线推理。`tk.py` 与 `web.py` 分别驱动桌面窗口与浏览器端，二者共用 session，并按 `sim.dt` 请求下一组、退出时关闭生成器和离屏渲染器。`viewer` 默认加载 `configs/viewer.yaml`。

### 5.3 `data`

```python
# schema.py（SCHEMA_VERSION 由 config.py 定义并在此重导出，避免 sim 反向依赖 data）
SCHEMA_VERSION_V2 = 2
SCHEMA_VERSION_V3 = 3
SCHEMA_VERSION = SCHEMA_VERSION_V3
SUPPORTED_SCHEMA_VERSIONS = (2, 3)
CAM_ORDER = ("front", "left", "right", "back")  # 从 geometry.py 重导出
def validate_episode(ep: Mapping[str, np.ndarray | str]) -> None  # 兼容 v2/v3 形状、dtype、旋转正交性与 fg_mask

# viz.py
def viz_episode(episode_path, out_dir, step=0, drone_index=0) -> dict[str, Path]

# features.py（通过 PatchEncoder Protocol 接收编码器，不反向依赖 models）
def feature_cache_dir(feats_dir, cfg: EncoderConfig) -> Path
def cache_features(raw_dir, out_dir, encoder, cfg, ...) -> dict[str, int]  # 幂等；写 manifest.json
def load_manifest(cache_dir, expected=None, *, cfg=None) -> Manifest       # 不匹配则 raise

# dataset.py
@dataclass(frozen=True)
class Sample:
    ctx_feats: Tensor | None      # (S, 4, N, C)  多尺度上下文（S>=2），缓存模式
    ctx_rgb: Tensor | None        # (S, 4, 3, H, W)  [0, 1]，在线编码 / copy_nearest_cam 模式
    ctx_T_tgt: Tensor             # (S, 4, 4, 4)  各上下文相机 → 目标时刻 Base 系 的变换
    K_ctx: Tensor                 # (4, 3, 3)  4 路独立内参，已同步缩放到 encoder.res（schema v2/v3）
    tgt_T: Tensor                 # (4, 4)  无人机相机 → 目标时刻 Base 系
    K_tgt: Tensor                 # (3, 3)
    tgt_rgb: Tensor               # (3, Hd, Wd)  [-1, 1]
    prev_rgb: Tensor              # (3, Hd, Wd)  [-1, 1]，同一台无人机的 t-1 图像
    prev_T: Tensor                # (4, 4)  同一台无人机 t-1 时刻相机 → 目标时刻 t Base 系（M4）
    meta: dict[str, int]          # seed, t, m
    fg_mask: Tensor | None = None # (Hd, Wd) uint8，schema v3 前景掩码（0=背景，1=静态，2=动态）
@dataclass(frozen=True)
class SampleBatch: ...            # 批维度堆叠容器，含 .to(device) 与形状校验
def collate_samples(samples) -> SampleBatch
class EpisodeDataset(torch.utils.data.Dataset):
    def trajectories(self) -> list[tuple[int, int, int]]              # (seed, drone_index, num_steps)
    def find_index(self, seed: int, step: int, drone_index: int) -> int
    def sample_bucket_fields(self, index: int) -> tuple[float, float, float, bool, bool]  # M7 四维分桶原始字段
    def sample_view_azimuth_deg(self, index: int) -> float            # M10 目标时刻 Base 系相对方位角（度）
class RolloutWindowDataset(torch.utils.data.Dataset): ...             # M10 连续 L 步滚动窗口（Self-Forcing）
def collate_rollout_windows(windows) -> list[SampleBatch]
def make_dataset(cfg, split="train", use_cache: bool = True, ...) -> EpisodeDataset
```
- 位姿换算全部在 `dataset.py` 里用 `geometry` 完成，**模型侧只拿到"已在目标 Base 系下"的变换**。`K_ctx` 在加载时通过 `geometry.scale_K` 缩放到 `encoder.res` 像素坐标系，与特征网格一致。`EpisodeDataset` 按 `DataConfig.max_cached_episodes`（默认 512）延迟缓存 RGB 与 `.npy` mmap 句柄，保证多 worker DataLoader 安全与高吞吐。

### 5.4 `models`

```python
# encoder.py
class FrozenEncoder(nn.Module):
    @classmethod
    def from_config(cls, cfg: EncoderConfig, *, local_files_only=None) -> "FrozenEncoder"
    def preprocess(self, rgb: Tensor) -> Tensor    # (B,3,H,W) [0,1] -> 缩放并按预训练均值/方差归一化
    def encode(self, rgb: Tensor) -> Tensor        # (B,3,H,W) -> (B,N,C)，no_grad，可选 2×2 池化
    def encode_online(self, rgb: Tensor, *, with_grad: bool = True) -> Tensor  # M6 在线编码（保留 LoRA 梯度）
    def encode_frozen(self, rgb: Tensor) -> Tensor                             # M6 disable_adapter() 零拷贝冻结教师特征
    def enable_lora(self, r: int, alpha: int) -> None
    def enable_gradient_checkpointing(self) -> None                            # activation_checkpointing(use_reentrant=False)
    def lora_parameters(self) -> list[nn.Parameter]
    def lora_state_dict(self) -> dict[str, Tensor];  def load_lora_state_dict(self, state) -> None
    def encoder_meta(self) -> dict[str, object]
# aux.py（M6）
class CrossCamPredictor(nn.Module):
    def forward(self, visible_feats, visible_rays, masked_rays) -> Tensor      # 跨相机预测被遮蔽视角的特征 token
# regress.py（M2）
class RegressBaseline(nn.Module):
    def forward(self, ctx_feats, ctx_T_tgt, tgt_T, K_tgt) -> Tensor   # (B,3,Hd,Wd) [-1,1]
# rays.py（M3）
def plucker_rays_numpy(K, T_B_C, h, w, patch) -> np.ndarray           # (..., N_patch, 6) 纯 numpy 参考
def plucker_rays(K, T_B_C, h, w, patch) -> Tensor                     # (..., N_patch, 6)，patch 中心像素
# generator.py（M3/M4）
def add_prev_noise(prev, noise_level, *, generator=None) -> Tensor    # (1-s)*prev + s*eps，训练与滚动推理共用
@dataclass(frozen=True)
class GeneratorCondition: ctx_feats, rays_ctx, rays_tgt, prev=None, rays_prev=None, prev_noise=None, prev_mask=None
def build_condition(ctx_feats, ctx_T_tgt, K_ctx, tgt_T, K_tgt, *, encoder_res, drone_res, tgt_patch, prev=None, prev_T=None, prev_noise=None, prev_mask=None) -> GeneratorCondition
def math_attention_ctx(enabled: bool = True) -> ContextManager[None]  # M5 JVP 数学注意力开关
class Generator(nn.Module):
    def __init__(self, ..., use_prev: bool = False)                   # M3 checkpoint 默认 False 无缝兼容
    def sample_camera_mask(self, batch, device, dropout_generator=None) -> Tensor | None  # 供 MeanFlow 多次前向共享掩码
    def forward(self, x_t, t, ctx_feats, rays_ctx, rays_tgt, *, r=None, prev=None, rays_prev=None, prev_noise=None, prev_mask=None, use_math_attn=None, dropout_generator=None, cam_mask=None) -> Tensor  # x_hat
# sampler.py（M3/M4/M5）
def sample(gen, cond, steps: int = 50, kind: Literal["fm", "meanflow"] = "fm", generator=None) -> Tensor  # 均采用 0<=t<=r<=1 x-prediction 桥接
```

**生成器内部张量流**（默认 128×128，patch 8，dim 512）

```
x_t (B,3,128,128) ── patchify(8) ──► (B,256,192) ─ Linear→512 ─ + pos + ray_embed(tgt) ──┐
prev (B,3,128,128) ─ patchify(8) ─ Linear→512 + pos + ray_embed(prev) + noise_emb (M4) ──┼─► Cross-Attn KV (≤768)
ctx feats (B,2,4,N,768) ─ Linear→512 ─ + ray_embed(ctx) + cam/time emb ─► (B,≤512,512) ──┘
t / (r,t) ─ sinusoidal ─ t_mlp + dt_mlp(r-t) ─► c (B,512)  → AdaLN 调制                   │
                                                                                         ▼
          [ DiT block × depth ]  self-attn(QK-Norm) → cross-attn(ctx+prev, QK-Norm) → MLP （AdaLN-Zero）
                                                                                         │
          Linear → (B,256,192) ─ unpatchify ─► x_hat (B,3,128,128)    # x-prediction
```
- 注意力统一用 `F.scaled_dot_product_attention`；MeanFlow 的 JVP 路径通过 `math_attention_ctx` 或 `use_math_attn=True` 切到数学注意力（见 ADR-4）。
- 训练目标由 `train/losses.py` 把 `x_hat` 与目标图像换算成各阶段损失，**生成器本身不含损失**。

### 5.5 `train`

```python
# losses.py
class LpipsLoss(nn.Module)                                            # 显式关闭外层 autocast，保持 VGG fp32
def sample_fm_inputs(x1, *, generator=None) -> tuple[Tensor, Tensor]  # 线性插值构造 (x_t, t)
def sample_prev_condition(prev_rgb, *, noise_max, p_drop_prev, generator=None) -> tuple[Tensor, Tensor, Tensor]  # M4
def x_prediction_loss_breakdown(x_hat, x1, *, lpips_fn=None, lpips_weight=0.0) -> tuple[Tensor, float, float]
def loss_regress(x_hat, x1, ...) -> Tensor
def loss_fm(gen, x1, cond, ...) -> Tensor                             # x 空间 MSE + λ·LPIPS（fm / fm_rec 共用）
def sample_meanflow_times(batch, device, *, flow_ratio=0.5, t_eps=0.05, generator=None) -> tuple[Tensor, Tensor]  # 0<=t<=r<=1（M5）
def meanflow_loss_breakdown(gen, x1, cond, *, variant="pmf", ...) -> tuple[Tensor, float, float, float]  # pmf(JVP)/emf(半群) + 自适应权重（M5）
def loss_meanflow(gen, x1, cond, *, variant: Literal["pmf", "emf"] = "pmf", ...) -> Tensor  # （M5）
def temporal_diff_loss(x_hat, x1, prev_pred_clean, prev_gt_clean, prev_mask=None) -> Tensor  # （M10 时序差分）
def loss_aux_cross_cam(predictor, student_feats_curr, ctx_rgb_curr, rays_ctx_curr, teacher_encode, *, generator=None) -> Tensor  # （M6 余弦距离）
# loop.py
def lr_multiplier(step, total_steps, *, schedule="constant", warmup_steps=0, min_lr_ratio=0.1) -> float
def run(cfg: Config, stage: Literal["regress", "fm", "fm_rec", "meanflow", "lora"], run_dir: Path, *, resume=False, init_from=None, overfit_seed=None, ...) -> Path
```
- `loop.py` 负责：构建模型/数据、优化器（`lora` 阶段使用双学习率分组）、LR 调度（`constant`/`cosine`）、EMA（同时覆盖生成器与 LoRA 适配器）、AMP（模型前向走 `device.autocast_ctx`，损失与 JVP/半群目标在 fp32 计算）、训练期条件消融开关（`ablation_no_pose`/`ablation_no_time`）、日志、checkpoint、resume。
- 阶段差异只体现在"用哪个损失 + 哪些条件被启用"，循环本身不分叉。
- checkpoint 内容：`stage`、`step`、`model`、`ema`、`optimizer`、`scheduler`、`model_meta`、`meanflow_variant`、`config`（YAML 字符串）、`git_hash`、`versions`；`lora` 阶段额外仅存轻量 `encoder_lora` / `encoder_lora_ema` / `encoder_meta` / `lora_base_stage` / `lora_config`（不存 340 MiB 冻结主干）。

### 5.6 `evaluate`

```python
# buckets.py（M7，按 SPEC §10 拆分；M10 扩展视角象限）
@dataclass(frozen=True)
class MetricSummary: mean, std, median, p95
@dataclass(frozen=True)
class SampleBucketMeta: distance_m, height_m, step_yaw_deg, spring_arm_shortened, occlusion_hidden, view_azimuth_deg=None
def bucketize(sample_meta: SampleBucketMeta) -> dict[str, str]             # 4–5 维分桶标签（含可选 view_quadrant）
def aggregate_buckets(metas, lpips_vals, psnr_vals, ssim_vals) -> dict[str, dict[str, BucketStats]]
# metrics.py
AblationMode = Literal["none", "no_pose", "no_time", "drop_1cam", "drop_2cam"]
@dataclass(frozen=True)
class LoadedCheckpoint: stage, model, using_ema, sampler_kind, encoder=None
def to_unit_range(images: Tensor) -> Tensor
def lpips_score(a, b, *, metric=None) -> Tensor;  def psnr(a, b) -> Tensor;  def ssim(a, b) -> Tensor
def baseline_copy_nearest_cam(sample: Sample) -> Tensor
def load_checkpoint_bundle(checkpoint_path, *, use_ema=True, device=None, encoder=None, merge_lora=False) -> LoadedCheckpoint
def predict_batch(stage, model, batch, *, steps=50, ablation="none", ...) -> Tensor
def evaluate_copy_nearest_cam(cfg, *, split="val", compute_buckets=False, ...) -> EvalReport   # 含 foreground_metrics
def evaluate_checkpoint(checkpoint_path, cfg, *, split="val", steps=50, ablation="none", compute_buckets=False, ...) -> EvalReport
def evaluate_checkpoint_multi_steps(checkpoint_path, cfg, *, steps_list, split="val", ablation="none", compute_buckets=False, ...) -> list[EvalReport]
# rollout.py（M4/M7，从 metrics.py 独立拆分；M10 支持 drift_threshold）
def temporal_flicker(preds_unit, tgts_unit) -> tuple[float, float]         # 相邻帧差分 L1 误差与幅度比
def rollout_trajectories_batch(stage, model, dataset, trajectories, *, drop_cams=0, ...) -> list[tuple[Tensor, Tensor]]
def evaluate_rollout(checkpoint_path, cfg, *, split="val", rollout_steps=10, drop_cams=0, drift_threshold=1.3, ...) -> RolloutReport
# bench.py（M5/Phase 0，M8/M9 支持 merge_lora 合并测速）
def measure_encoder_latency(encoder, res, device, *, warmup=10, iters=50) -> EncoderLatencyStats
def measure_latency(gen, cond, steps, device, *, kind="meanflow", warmup=10, iters=50) -> LatencyStats
def benchmark_latency(cfg, *, checkpoint_path=None, steps_list=None, include_encoder=False, merge_lora=False, ...) -> BenchReport
# charts.py（M7，纯 Pillow 零额外依赖）
def plot_drift_curves(series, out_path, ...) -> Path
def plot_pareto_steps(points, out_path, ...) -> Path
def build_qualitative_panel(rows, out_path, ...) -> Path
# report.py（M3 单步对比图、M4 滚动条带图、M7 综合报告汇总）
def sample_checkpoint(checkpoint_path, cfg, *, seed, step=1, drone_index=0, steps=50, out_dir=..., ...) -> dict[str, Path]
def sample_rollout_checkpoint(checkpoint_path, cfg, *, seed, start_step=1, drone_index=0, rollout_steps=10, steps=50, ...) -> dict[str, Path]
def build_report(manifest, out_dir) -> dict[str, Path]                     # report.json + summary.md + 3 张 PNG 图
```

---

## 6. 配置系统

- 单一 YAML → `Config` dataclass；`--set a.b.c=value` 覆盖；每次运行把最终配置快照写进 `runs/<name>/config.yaml`。
- 顶层分区：`sim`、`data`、`encoder`、`model`、`train`、`eval`。
- 机器差异只放在 `configs/mac_debug.yaml` 与 `configs/linux_main.yaml`（见 SPEC §8.1）。
- 路径配置用相对仓库根的路径，避免写死机器路径。

---

## 7. 平台抽象

| 关注点 | 做法 |
|---|---|
| 设备选择 | 只经 `device.get_device()` |
| 精度 | 只经 `device.autocast_ctx()`；cuda=bf16，mps/cpu=fp32 |
| 缺算子（MPS） | 设 `PYTORCH_ENABLE_MPS_FALLBACK=1`；日志中记录回退的算子，避免悄悄变慢 |
| MuJoCo 后端 | Linux 在 CLI 入口设置 `MUJOCO_GL=egl`（**必须在 `import mujoco` 之前**）；Mac 不设；`viewer` 使用相同的离屏后端并通过 Tk 显示 |
| 注意力 | 统一 SDPA；不依赖 flash-attn/xformers；不用 `torch.compile` |
| 计时 | 计时前后调用 `device.sync()` |

---

## 8. 测试策略

| 层级 | 内容 | 标记 |
|---|---|---|
| 单元 | `geometry`：GL→CV 转换、`relative`/`invert` 往返、重投影已知点 | 默认 |
| 单元 | `layout`：随机 100 个 seed 全部有效；A* 路径不穿几何体 | 默认 |
| 单元 | `schema`：好/坏 episode 的校验结果 | 默认 |
| 集成 | `record`：tiny episode 确定性、真实 GL 重投影、可见性、禁止 `mj_step`、spawn 多进程 | 默认 |
| 集成 | `viz`：上下文/无人机/重投影图片导出与下标校验 | 默认 |
| 单元 | `encoder`：本地小 DINOv3 归一化/缩放/2×2 池化/LoRA 梯度与参数冻结 | 默认 |
| 单元/集成 | `features_dataset`：特征缓存幂等性、manifest 拒绝不匹配、目标 Base 系位姿换算与内参缩放 | 默认 |
| 单元/集成 | `metrics_and_regress`：PSNR/SSIM/LPIPS（mock）、`copy_nearest_cam`、regress 训练/resume/评估、依赖边界 | 默认 |
| 单元 | `rays`：torch 实现与 numpy 参考一致（容差 1e-5） | 默认 |
| 单元 | `generator`：tiny 配置（CPU）前向/反向、形状、有限性 | 默认 |
| 单元 | `meanflow`：时间对边界、pMF JVP 与中心差分一致、半群 EMF 小步长极限一致、弯曲轨迹 1/2/4 步精确采样、LR 调度与端到端 `bench` 契约 | 默认 |
| 单元/集成 | `lora_stage`：`encode_frozen` 与冻结主干逐比特一致、`lora_state_dict` 往返、`CrossCamPredictor` 梯度隔离、`--stage lora`（`pmf`/`emf` ± `aux_cross_cam`）与评估/滚动/采样闭环 | 默认 |
| 单元/集成 | `buckets_and_report`：四维分桶边界与零样本桶聚合、`temporal_flicker` 单调性、评估/训练期消融、`--drop-cams` 滚动与 `rvz report` 端到端产出 | 默认 |
| 集成 | `test_pipeline_tiny`：生成 2 个 episode → 用**假编码器**缓存特征 → 跑 2 个训练步（`regress`/`fm`/`fm_rec`/`meanflow`）→ 多步评估/采样/`bench` | 默认（不下载大文件） |
| 慢 | 真实 DINOv3 前向；单 episode 过拟合（G3①） | `slow` |
| 设备 | MPS/CUDA 上的前向与 `jvp` 探测 | `gpu` |

- 默认测试必须能在 Mac CPU 上跑完，且不联网下载模型。
- "假编码器"是一个返回随机/确定性 token 的 `nn.Module`，与 `FrozenEncoder` 同接口。

---

## 9. 关键设计决策（ADR-lite）

| # | 决策 | 理由 | 代价 |
|---|---|---|---|
| ADR-1 | `sim` 不依赖 torch，仅以 npz 交付数据 | 仿真可在独立轻量环境运行；多进程 worker 更轻；可接入别的仿真器 | 多一层文件 IO |
| ADR-2 | 小车只做运动学，不调用 `mj_step` | 更快、无卡死/穿模；本任务不需要物理 | 不能研究接触动力学 |
| ADR-3 | 像素空间 + x-prediction，不用 VAE/RAE | 去掉解码器与域差距；pMF 证明可行；128×128 token 数小 | 分辨率提高时计算增长快 |
| ADR-4 | MeanFlow 训练提供 `pmf` 与 `emf` 两种；JVP 路径走数学注意力 | JVP 与原生 Flash Attention 不兼容；`emf` 免 JVP，适合 Mac | 两套实现要维护 |
| ADR-5 | 特征离线缓存；LoRA 阶段改在线编码 | 冻结时训练快、省显存；微调必须有梯度 | 两条数据路径（`ctx_feats` / `ctx_rgb`） |
| ADR-6 | episode 只存世界位姿，相对位姿加载时算 | 避免重复存储与不一致；递归需要跨步换算 | 加载端有换算代码，须测试 |
| ADR-7 | 最终数据集只在 Linux 生成 | 跨平台渲染有细微像素差异，避免混合分布 | Mac 不能产出最终数据 |
| ADR-8 | 配置用 dataclass + YAML，不用 Hydra | 依赖少、可读 | 功能少，复杂覆盖需手写 |
| ADR-9 | 单一包 + `rvz <子命令>` 入口，无 scripts/ | 简洁，agent 好找入口 | 子命令多了需整理 |
| ADR-10 | 仅用世界位姿的 4×4 矩阵，不存四元数 | 消除四元数顺序/符号歧义 | 略占空间 |

---

## 10. 扩展点（含 v2 预案，见 SPEC §13）

- **换仿真器**：写一个适配器，输出符合 `schema v2/v3` 的 npz 即可；下游不改。RoboCasa 需单独环境（要求特定 Python 版本和分支），只通过 npz 交换。
- **换编码器与升分辨率（v2-M8，已落地）**：`EncoderConfig.id`/`res`/`pool_2x2` + 特征缓存 manifest 自动区分；224×256 高分阶段采用纯像素空间 **Hourglass DiT**（`patch=8`, `hourglass_shallow=2`：前后 2 层 32×32 高分自/交叉注意 + 中间 8 层 2×2 合并 16×16 瓶颈，兼顾斜线锐度与 25+ fps 实时帧率），训练支持 `grad_accum_steps` 与 `p_drop_end` 余弦退火，LoRA 部署前通过 `FrozenEncoder.merge_lora()`（`merge_and_unload()`）消除适配器前向开销。
- **实时交互预览推理钩子（v2-M8，已落地）**：`rvz viewer --checkpoint` 保持 `rvz.sim` 严格不导入 `torch`；由 `sim.record.InteractiveSimLoop` 输出纯 numpy `LiveFrame`（RGB 与真实 GL 位姿），在 `viewer.py` 的 `LiveInferenceSession`（与 Tk 解耦，支持 `--headless-steps` 压测）中接入在线推理，实现“小车 4 路 | 真值无人机 | 实时滚动生成”三栏同步预览与鼠标/键盘实时调机位。
- **动态物体与随机化场景的 `schema v3` 兼容策略（v2-M9）**：新增动态障碍/前景掩码字段（如可选 `fg_mask` 或逐帧物体位姿）时将 `SCHEMA_VERSION` 升至 `3`，在 `data/schema.py` 与 `data/dataset.py` 中对 `v2` 与 `v3` 做显式版本分发（`v2` 只读兼容不破坏，`v3` 解锁前景区域指标与多帧历史窗口）。
- **360° 自由机位与 Self-Forcing 长程训练（v2-M10）**：`Generator` 与 `Sample` 位姿接口已使用通用 4×4 矩阵与 Plücker 射线，天然支持 360° 任意机位，仅需放宽 `sim/rig.py` 采样范围并扩展 `evaluate/buckets.py` 的象限分桶；Self-Forcing 滚动训练可在 `train/loop.py` 中作为 `meanflow` 的可选滚动展开步骤复用同一 `Generator` 与采样器。
- **输出多帧小片段（可选）**：在 `Sample` 增加 `tgt_rgb_seq`，生成器输出 token 维度扩展；采样器接口不变。

---

## 11. 已知限制

- 无人机能看到小车相机看不到的区域（被货架遮挡），这部分只能靠猜；通过限制无人机距离/朝向、时间上下文缓解，通过四维分桶评估暴露（v1 实测近距弹簧臂缩短段 `<1.40 m` 与急弯 `≥6°/步` 为主要难点）。
- v1 主线统一使用单布局静态小型仓库 `small_warehouse`，M7 `ab_train_no_pose` 消融量化出静态仓库正后方先验下界为 LPIPS `0.3230`（Plücker 射线贡献 46.9% 进一步降幅至 `0.1714`）；跨物体/动态场景与 360° 自由机位泛化已规划入 v2-M9/M10（SPEC §13）。
- 自由相机无滚转；本任务不需要。
- Mac 上 bf16、JVP、部分算子可能不可用（见 SPEC §8、§12.2），Mac 只承担调试角色（当前按用户指示暂停 Mac 侧验证，但保持设备无关代码与 `mac_debug.yaml` 兼容）。
