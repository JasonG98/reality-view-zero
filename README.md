# reality-view-zero (rvz)

**无 3D 重建、无 VAE 解码器，端到端从车载 4 路相机实时合成 360° 无人机视角画面。**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![MuJoCo](https://img.shields.io/badge/Sim-MuJoCo-008080)](src/rvz/sim/assets/README.md)
[![1-Step E2E](https://img.shields.io/badge/1--Step%20E2E-57.8%20FPS%20%40%20256%C3%97256-2EA44F)](#实测指标与性能基准)
[![VRAM](https://img.shields.io/badge/Peak%20VRAM-828%20MiB-blueviolet)](#实测指标与性能基准)

在 MuJoCo 仓库仿真环境中，仅输入地面小车前/左/右/后 4 路车载相机图像与目标无人机相机位姿，通过 **冻结 DINOv3-B 特征 + Plücker 射线几何条件 + 像素空间 Hourglass DiT MeanFlow**，在单张消费级 GPU（RTX 5060 Ti 16G）上以 **57.8 FPS（1 步）/ 23.1 FPS（4 步）** 实时生成 256×256 无人机视角画面，并支持动态障碍场景、360° 自由机位与 30 步零漂移自回归滚动推理。

<p align="center">
  <img src="docs/assets/live_viewer_360.png" alt="实时交互预览：左侧 4 路车载相机，中间无人机真值视角，右侧 4 步 MeanFlow 实时生成" width="100%">
  <br>
  <sub><b>实时在线推理实测（M10 Self-Forcing，256×256，4 步 40.8 ms / ~24.5 FPS，360° 侧视机位 az=98.9°）：</b>左栏为小车 4 路原始视角，中栏为 MuJoCo 无人机真值，右栏为模型实时滚动生成。</sub>
</p>

---

## 核心特性

- **纯像素空间端到端生成**：直接预测去噪图像 `x_hat`（x-prediction）并基于 **MeanFlow（pMF / EMF）** 实现 1–4 步少步采样，不依赖显式 3D 重建（NeRF/3DGS）或 VAE/RAE 解码器。
- **高分辨率实时推理**：采用 **Hourglass DiT（~75.8M 参数）** 与 224×224 DINOv3-B 视觉特征，在 RTX 5060 Ti 上端到端（含 4 路在线编码）达到 **17.3 ms / 57.8 FPS（1 步）** 与 **43.4 ms / 23.1 FPS（4 步）**，峰值显存仅 **828 MiB**。
- **动态 OOD 与 360° 自由机位**：支持静态仓库、动态移动障碍与光照扰动（Schema v3），以及后视/侧视/前斜 360° 自由机位合成；结合 **Self-Forcing** 时间递归训练，在 30 步自回归滚动及随机丢 1 路相机压力测试下保持零漂移（`drift_ratio = 0.934 / 0.893`）。
- **双端实时交互预览**：内置 **Tk 桌面端** 与 **FastAPI + WebSocket 浏览器端（`--web`）**，支持实时三栏对比、自由拖拽调整无人机机位（距离/仰角/方位角）、切换采样步数与误差热力图。
- **跨平台解耦设计**：`rvz.sim` 与 PyTorch 完全解耦；一套代码通过 YAML 配置同时适配 **Linux + RTX 5060 Ti 16G（CUDA bf16）** 与 **Mac M1 Pro（MPS fp32）**。

---

## 系统架构

```mermaid
flowchart LR
    subgraph Sim["MuJoCo 仿真 / 传感器输入"]
        C["4 路车载相机<br/>front / left / right / back<br/>(t-1, t)"]
        P["目标无人机位姿<br/>T_world_drone (4×4)"]
        Prev["上一帧预测<br/>x_hat(t-1)"]
    end

    subgraph Enc["视觉与几何编码"]
        DINO["冻结 DINOv3-B<br/>(可选 LoRA 合并零开销)"]
        Rays["Plücker 射线嵌入<br/>(6D 几何条件)"]
    end

    subgraph Gen["像素空间生成器 (~75.8M)"]
        HG["Hourglass DiT<br/>x-prediction + MeanFlow<br/>(1–4 步采样 / Self-Forcing)"]
    end

    C --> DINO
    P --> Rays
    DINO --> HG
    Rays --> HG
    Prev --> HG
    HG --> Out["无人机视角画面<br/>256×256 RGB"]
```

---

## 实测效果展示

### 1. 实时交互预览（动态障碍 + 360° 自由机位）

在未见过的测试场景（`test_ood`）中，模型能够根据小车四路相机实时感知移动障碍物并将其准确投射到任意 360° 无人机视角中。下图展示了小车行驶至第 49 步、机位切换至前斜角（`az=-120.9°`）时的实时三栏对比——右侧相机拍到的蓝色动态货车在无人机生成视角中被准确还原：

<p align="center">
  <img src="docs/assets/live_viewer_dynamic.png" alt="前斜角动态障碍实时预览" width="100%">
  <br>
  <sub>M10 Self-Forcing 实时预览第 199 次迭代（4 步 44.6 ms，前斜视角 <code>az=-120.9°</code>，含动态移动货车）。</sub>
</p>

### 2. 单步生成效果演进（1-Step MeanFlow，16–17 ms 端到端）

以下均为 **独立测试集（未参与训练）** 上仅用 **1 步采样** 的实测输出，四栏依次为：**输入 4 路车载相机**、**1 步预测（Pred）**、**真值（GT）**、**2 倍绝对误差图（Abs Diff ×2）**。

**M8 · 静态仓库高清（256×256，1 步 LPIPS 0.2278 / PSNR 24.10 dB / SSIM 0.7487）**
<p align="center">
  <img src="docs/assets/sample_m8_static.png" alt="M8 静态高清单步生成对比" width="100%">
</p>

**M9 · 动态障碍 + 光照扰动 OOD（LoRA+Aux，1 步 LPIPS 0.2515 / PSNR 20.46 dB / SSIM 0.6785）**
<p align="center">
  <img src="docs/assets/sample_m9_dynamic_ood.png" alt="M9 动态 OOD 场景单步生成对比" width="100%">
</p>

**M10 · 360° 自由机位侧视 + 动态 OOD（Self-Forcing，1 步 LPIPS 0.2787 / PSNR 19.51 dB / SSIM 0.6326）**
<p align="center">
  <img src="docs/assets/sample_m10_free360.png" alt="M10 360度自由机位侧视单步生成对比" width="100%">
</p>

### 3. 30 步自回归滚动稳定性与抗丢相机鲁棒性

在 30 步连续自回归滚动中（每步将模型自身上一帧输出喂回下一步），Self-Forcing 训练有效抑制了误差累积与画面发糊（单条轨迹 `step1 LPIPS 0.3878 → step30 0.3688`，`drift_ratio = 0.951`）：

<p align="center">
  <img src="docs/assets/rollout30_strip.jpg" alt="M10 30步自回归滚动条带图" width="100%">
  <br>
  <sub><b>30 步滚动序列采样（seed=20000 侧视机位，4 步采样）：</b>上行 Pred、中行 GT、下行 Diff×2，从 <code>k=1</code> 到 <code>k=30</code> 全程稳定无崩塌。</sub>
</p>

在 75 条独立测试轨迹上对比 Teacher-Forcing（TF）与 Self-Forcing（SF），包括**正常 4 路相机**与**随机丢 1 路相机（`drop1`）**两种工况，以及不同采样步数的**质量–延迟帕累托前沿**：

| 30 步滚动漂移曲线（常规 vs 丢 1 路相机） | 质量 vs 端到端延迟帕累托图（RTX 5060 Ti） |
| :---: | :---: |
| <img src="docs/assets/drift_curves.png" alt="10步与30步滚动漂移曲线" width="100%"> | <img src="docs/assets/pareto_steps.png" alt="质量与端到端延迟帕累托图" width="100%"> |

---

## 实测指标与性能基准

所有数据均来自 Linux（NVIDIA GeForce RTX 5060 Ti 16G，CUDA bf16）独立测试集实测（详见 `runs/gates/G7–G10_linux.json`）。

### 单帧生成质量（独立 Test / Test-OOD）

| 阶段与模型 | 分辨率 | 测试场景 | 采样步数 | LPIPS ↓ | PSNR (dB) ↑ | SSIM ↑ | 相对 `copy_nearest_cam` LPIPS 降幅 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **v1 Final** (Frozen DiT EMF+Rec) | 128×128 | 静态仓库（100 eps） | 1 | **0.1519** | **24.08** | **0.7727** | -74.8% (vs 0.6025) |
| **v2 M8** (Hourglass-DiT EMF+Rec) | 256×256 | 静态仓库（50 eps） | 1 | **0.2176** | **23.07** | **0.7397** | -65.3% (vs 0.6276) |
| **v2 M9** (Hourglass-DiT LoRA+Aux) | 256×256 | 动态障碍+光照 OOD（50 eps） | 1 | **0.2456** | **20.41** | **0.6860** | -61.1% (vs 0.6315) |
| **v2 M10** (Self-Forcing 360°) | 256×256 | 动态+360°自由机位 OOD（50 eps） | 1 | **0.3307** | **18.55** | **0.6160** | -48.8% (vs 0.6460) |

> **关键消融发现**：在动态 OOD 场景（M9）中，去除 Plücker 位姿条件会导致前景区域 LPIPS 从 `0.3779` 恶化至 `0.5466`（位姿条件贡献 **30.9%** 前景误差降幅）；在 360° 自由机位（M10）中，后视 / 侧视 / 前斜三个象限的 1 步 LPIPS 均衡落在 `0.3202 / 0.3360 / 0.3318`。

### 30 步自回归滚动稳定性（M10 Test-OOD，75 条轨迹，4 步采样）

| 模型 | 工况 | Step 1 LPIPS | Step 30 LPIPS | Drift Ratio (≤1.25) | Mean LPIPS ↓ | 时序闪烁 L1 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| M10 Teacher-Forcing | 正常 4 相机 | 0.3863 | 0.3860 | 0.999 | 0.3975 | 0.0741 |
| **M10 Self-Forcing** | **正常 4 相机** | **0.3753** | **0.3506** | **0.934** | **0.3647 (-8.3%)** | **0.0712 (-3.9%)** |
| M10 Teacher-Forcing | 丢 1 路相机 | 0.4482 | 0.4193 | 0.935 | 0.4307 | 0.0794 |
| **M10 Self-Forcing** | **丢 1 路相机** | **0.4398** | **0.3928** | **0.893** | **0.4080 (-5.3%)** | **0.0788 (-0.8%)** |

### 端到端推理延迟与显存（RTX 5060 Ti 16G，batch=1，含 4 路 DINOv3-B 在线编码）

| 模型 | 4 路编码 (ms) | 1 步 E2E | 2 步 E2E | 4 步 E2E | 峰值显存 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| v1 Final (128×128) | 4.06 | 9.23 ms (**108.3 FPS**) | 14.07 ms (**71.1 FPS**) | 23.92 ms (**41.8 FPS**) | 773.9 MiB |
| v2 M8 Hourglass-DiT (256×256) | 8.03 | 15.98 ms (**62.6 FPS**) | 23.45 ms (**42.6 FPS**) | 38.66 ms (**25.9 FPS**) | 820.3 MiB |
| v2 M9 LoRA-Merged (256×256) | 8.12 | 17.22 ms (**58.1 FPS**) | 25.82 ms (**38.7 FPS**) | 43.08 ms (**23.2 FPS**) | 828.0 MiB |
| v2 M10 Self-Forcing (256×256) | 8.14 | 17.31 ms (**57.8 FPS**) | 25.99 ms (**38.5 FPS**) | 43.35 ms (**23.1 FPS**) | 828.0 MiB |

---

## 快速开始

### 1. 环境安装与自检

需要 Python 3.11+ 与 [uv](https://docs.astral.sh/uv/)（Linux 需确保 NVIDIA EGL 可用；RTX 5060 Ti 需 PyTorch ≥2.7 + CUDA 12.8）：

```bash
uv sync
uv run rvz doctor              # 环境、设备、MuJoCo EGL 与基础依赖检查
uv run rvz doctor --download   # 首次运行下载 DINOv3-B 与 LPIPS 权重（需联网）
```

### 2. 实时交互预览（桌面端 & 浏览器 Web 端）

**纯仿真高分辨率预览**（默认使用 `configs/viewer.yaml`，左栏 4 路车载相机各 512×512，右栏无人机视角 768×768；场景为 AWS RoboMaker 无屋顶小型仓库，[资产来源与授权](src/rvz/sim/assets/README.md)）：

```bash
uv run rvz viewer --seed 10000          # 固定目检样例：通道内平滑 90° 转弯
uv run rvz viewer --seed 10008          # 固定目检样例：贴近货架连续转弯并触发弹簧臂缩短
```

**加载训练好的 checkpoint 实时滚动生成对比**（左 4 路输入、中无人机真值、右实时生成，支持交互调整机位与采样步数）：

```bash
# 桌面 Tk 窗口模式
uv run rvz viewer \
  --config checkpoints/v2_m10_sf_rec/config.yaml \
  --checkpoint checkpoints/v2_m10_sf_rec/model.pt \
  --seed 20000 --drone-index 1 --steps 4

# 浏览器 Web 模式（FastAPI + WebSocket，适合远程服务器/无头环境，默认 http://127.0.0.1:8765）
uv run rvz viewer --web \
  --config checkpoints/v2_m10_sf_rec/config.yaml \
  --checkpoint checkpoints/v2_m10_sf_rec/model.pt \
  --seed 20000 --drone-index 1 --steps 4
```

> 常用选项：`--drone-index` 切换机位、`--host 0.0.0.0 --port 8765` 开放局域网访问、`--set a.b.c=value` 临时覆盖配置项。

### 3. 完整数据、训练与评估流水线

<details>
<summary>点击展开完整 CLI 命令（数据生成 → 特征缓存 → 训练 → 评估 → 基准测试 → 单元测试）</summary>

```bash
# 1. 生成仿真数据（以 mac_debug.yaml 快速调试为例；主线训练使用 configs/linux_v2_m10.yaml）
uv run rvz gen-data --config configs/mac_debug.yaml --seeds 0:20 --workers 4
uv run rvz gen-data --config configs/mac_debug.yaml --seeds 10000:10004 --workers 4
uv run rvz viz-episode --episode data/raw/ep_000000.npz --out runs/viz/ep_000000

# 2. 离线提取并幂等缓存冻结 DINOv3-B 特征
uv run rvz cache-feats --config configs/mac_debug.yaml

# 3. 训练（统一训练入口，支持 regress / fm / fm_rec / meanflow / lora 等阶段）
uv run rvz train --config configs/mac_debug.yaml --stage regress --run regress_d0

# 4. 评估单帧质量、分桶指标与 30 步自回归滚动漂移
uv run rvz eval --config configs/mac_debug.yaml --baseline copy_nearest_cam --split val --out runs/eval_copy_nearest
uv run rvz eval --config checkpoints/v2_m10_sf_rec/config.yaml --checkpoint checkpoints/v2_m10_sf_rec/model.pt --split test --steps 1,4 --buckets
uv run rvz eval --config checkpoints/v2_m10_sf_rec/config.yaml --checkpoint checkpoints/v2_m10_sf_rec/model.pt --seeds 20000:20025 --rollout 30 --steps 4 --drift-threshold 1.25

# 5. 端到端延迟与显存基准测试 & 录制高清仓库画面
uv run rvz bench --config checkpoints/v2_m10_sf_rec/config.yaml --checkpoint checkpoints/v2_m10_sf_rec/model.pt
uv run rvz gen-data --config configs/viewer.yaml --seeds 0:1 --out data/warehouse_preview

# 6. 默认单元测试与代码检查（离线、使用假编码器与合成数据）
uv run pytest -m "not slow and not gpu"
uv run ruff check . && uv run ruff format --check .
```

更多子命令与参数说明请运行 `uv run rvz --help` 或 `uv run rvz <subcommand> --help`。

</details>

---

## 项目结构与文档

```text
reality-view-zero/
├── configs/                # 平台与里程碑配置（mac_debug / linux_main / linux_v2_m8~m10 / viewer）
├── docs/
│   ├── SPEC.md             # 需求规格、数据 schema、验收指标与变更记录
│   ├── ARCH.md             # 模块边界、依赖方向、核心接口与已否决方案
│   └── assets/             # README 实测展示图
├── src/rvz/
│   ├── sim/                # MuJoCo 仓库仿真、运动学小车、360° 无人机与录制（不依赖 torch）
│   ├── data/               # Episode schema 校验、特征缓存、Dataset 与重投影可视化
│   ├── models/             # DINOv3 编码器（含可选 LoRA）、Plücker 射线、Hourglass DiT 与 MeanFlow 采样器
│   ├── train/              # 统一训练循环、pMF/EMF/Self-Forcing 损失、EMA 与断点续训
│   ├── evaluate/           # LPIPS/PSNR/SSIM、四维分桶、滚动漂移、端到端 bench 与报告图表
│   ├── viewer/             # Tk 桌面端 & FastAPI+WebSocket 浏览器端实时交互预览
│   └── cli.py              # 统一 CLI 入口（rvz <subcommand>）
├── tests/                  # 单元测试与端到端集成测试
└── AGENTS.md               # 研发协作协议、里程碑门槛与平台注意事项
```

- [docs/SPEC.md](docs/SPEC.md)：需求定义、Episode Schema、各里程碑验收门槛（G0–G10）
- [docs/ARCH.md](docs/ARCH.md)：系统架构、单向依赖规则、模块接口与已否决路线记录
- [AGENTS.md](AGENTS.md)：协作规范、平台已知坑与提交规则
- [src/rvz/sim/assets/README.md](src/rvz/sim/assets/README.md)：仓库仿真场景来源与授权说明

> 数据集、运行产物与模型权重一律不进入版本库（`data/`、`runs/`、`checkpoints/` 已加入 `.gitignore`）。
