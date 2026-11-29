"""冻结视觉特征提取器：默认 DINOv3-B（patch 16），支持可选 2×2 池化与 LoRA（SPEC §5.1、ARCH §5.4）。"""

from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import try_to_load_from_cache
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoImageProcessor, AutoModel

from rvz.config import EncoderConfig
from rvz.device import autocast_ctx

LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


def _resolve_hf_revision(model_id: str, backbone: nn.Module) -> str:
    """从本地 HF 缓存目录提取 snapshot commit hash，用于写入特征缓存 manifest。"""
    cached = try_to_load_from_cache(model_id, "config.json")
    if isinstance(cached, str):
        return Path(cached).parent.name
    commit_hash = getattr(backbone.config, "_commit_hash", None)
    return str(commit_hash) if commit_hash else "unknown"


def _load_pretrained_components(
    model_id: str, local_files_only: bool | None
) -> tuple[nn.Module, tuple[float, float, float], tuple[float, float, float]]:
    """优先命中本地缓存，未缓存时自动联网下载。"""
    attempts = (local_files_only,) if local_files_only is not None else (True, False)
    last_error: OSError | None = None
    for offline in attempts:
        try:
            processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=offline)
            backbone = AutoModel.from_pretrained(model_id, local_files_only=offline)
            mean_seq = tuple(float(v) for v in processor.image_mean)
            std_seq = tuple(float(v) for v in processor.image_std)
            if len(mean_seq) != 3 or len(std_seq) != 3:
                raise ValueError(f"编码器归一化参数长度应为 3：mean={mean_seq}, std={std_seq}")
            return backbone, (mean_seq[0], mean_seq[1], mean_seq[2]), (std_seq[0], std_seq[1], std_seq[2])
        except OSError as exc:
            last_error = exc
            if offline is False or local_files_only is not None:
                raise
    assert last_error is not None
    raise last_error


class FrozenEncoder(nn.Module):
    """将 `[0, 1]` 的 RGB 批量编码为 patch token `[B, N, C]`；默认全量冻结。"""

    _mean: torch.Tensor
    _std: torch.Tensor

    def __init__(
        self,
        backbone: nn.Module,
        *,
        encoder_id: str,
        revision: str,
        input_res: int,
        patch_size: int,
        num_register_tokens: int,
        embed_dim: int,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        pool_2x2: bool = False,
    ) -> None:
        super().__init__()
        if input_res <= 0 or patch_size <= 0 or input_res % patch_size != 0:
            raise ValueError(f"input_res ({input_res}) 必须能被 patch_size ({patch_size}) 整除")
        raw_grid = input_res // patch_size
        if pool_2x2 and raw_grid % 2 != 0:
            raise ValueError(f"启用 pool_2x2 时 patch 网格边长 ({raw_grid}) 必须为偶数")
        if num_register_tokens < 0 or embed_dim <= 0:
            raise ValueError("num_register_tokens 必须非负且 embed_dim 必须为正")
        if any(s <= 0.0 for s in std):
            raise ValueError(f"归一化标准差必须为正：{std}")

        self.backbone: nn.Module = backbone
        self.encoder_id = encoder_id
        self.revision = revision
        self.input_res = input_res
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens
        self.embed_dim = embed_dim
        self.mean = mean
        self.std = std
        self.pool_2x2 = pool_2x2
        self.lora_enabled = False
        self.lora_merged = False
        self.lora_r = 0
        self.lora_alpha = 0

        self.register_buffer("_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    @classmethod
    def from_config(cls, cfg: EncoderConfig, *, local_files_only: bool | None = None) -> "FrozenEncoder":
        """按 EncoderConfig 加载预训练骨干与归一化参数。"""
        backbone, mean, std = _load_pretrained_components(cfg.id, local_files_only)
        model_cfg = backbone.config
        revision = _resolve_hf_revision(cfg.id, backbone)
        return cls(
            backbone,
            encoder_id=cfg.id,
            revision=revision,
            input_res=cfg.res,
            patch_size=int(model_cfg.patch_size),
            num_register_tokens=int(model_cfg.num_register_tokens),
            embed_dim=int(model_cfg.hidden_size),
            mean=mean,
            std=std,
            pool_2x2=cfg.pool_2x2,
        )

    @property
    def grid_size(self) -> int:
        raw_grid = self.input_res // self.patch_size
        return raw_grid // 2 if self.pool_2x2 else raw_grid

    @property
    def effective_patch_size(self) -> int:
        return self.patch_size * (2 if self.pool_2x2 else 1)

    @property
    def num_patches(self) -> int:
        return self.grid_size * self.grid_size

    def preprocess(self, rgb: torch.Tensor) -> torch.Tensor:
        """将 `(B, 3, H, W)` 的 `[0, 1]` 浮点图像缩放并按预训练均值/方差归一化。"""
        assert rgb.ndim == 4 and rgb.shape[1] == 3, f"期望 (B,3,H,W)，实际 {tuple(rgb.shape)}"
        assert rgb.is_floating_point(), f"期望浮点张量，实际 {rgb.dtype}"
        pixels = rgb
        if pixels.shape[-2:] != (self.input_res, self.input_res):
            pixels = F.interpolate(
                pixels,
                size=(self.input_res, self.input_res),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        mean = self._mean.to(device=pixels.device, dtype=pixels.dtype)
        std = self._std.to(device=pixels.device, dtype=pixels.dtype)
        return (pixels - mean) / std

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """提取 patch token `(B, N, C)`；启用 LoRA 时保留梯度。"""
        pixels = self.preprocess(rgb)
        output = self.backbone(pixel_values=pixels)
        tokens: torch.Tensor = output.last_hidden_state
        prefix_tokens = 1 + self.num_register_tokens
        patches = tokens[:, prefix_tokens:, :]
        raw_grid = self.input_res // self.patch_size
        expected_raw = raw_grid * raw_grid
        assert patches.shape == (rgb.shape[0], expected_raw, self.embed_dim), (
            f"patch token 形状异常：期望 {(rgb.shape[0], expected_raw, self.embed_dim)}，实际 {tuple(patches.shape)}"
        )
        if self.pool_2x2:
            spatial = patches.view(rgb.shape[0], raw_grid, raw_grid, self.embed_dim).permute(0, 3, 1, 2)
            pooled = F.avg_pool2d(spatial, kernel_size=2, stride=2)
            patches = pooled.permute(0, 2, 3, 1).reshape(rgb.shape[0], self.num_patches, self.embed_dim)
        return patches

    def encode(self, rgb: torch.Tensor) -> torch.Tensor:
        """无梯度前向（若启用 LoRA 则包含适配层权重）：经平台 autocast 输出 float32 `(B, N, C)`。"""
        self.backbone.eval()
        with torch.no_grad(), autocast_ctx(rgb.device):
            return self.forward(rgb).float()

    def encode_online(self, rgb: torch.Tensor, *, with_grad: bool = True) -> torch.Tensor:
        """M6 在线编码前向：保留主干 eval 态避免随机 dropout，按需保留 LoRA 梯度。"""
        self.backbone.eval()
        if not with_grad:
            with torch.no_grad(), autocast_ctx(rgb.device):
                return self.forward(rgb).float()
        with autocast_ctx(rgb.device):
            return self.forward(rgb).float()

    def encode_frozen(self, rgb: torch.Tensor) -> torch.Tensor:
        """冻结教师前向：若已挂载 LoRA 则临时屏蔽适配器，输出与原始冻结模型一致的特征。"""
        self.backbone.eval()
        if self.lora_enabled:
            assert isinstance(self.backbone, PeftModel)
            with torch.no_grad(), self.backbone.disable_adapter(), autocast_ctx(rgb.device):
                return self.forward(rgb).float()
        return self.encode(rgb)

    def enable_lora(self, r: int, alpha: int) -> None:
        """仅解冻 LoRA 适配层参数，保留主干冻结（SPEC §5.1）。"""
        if self.lora_enabled:
            raise RuntimeError("LoRA 已启用，禁止重复注入")
        if r <= 0 or alpha <= 0:
            raise ValueError(f"LoRA 参数必须为正：r={r}, alpha={alpha}")
        lora_cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=list(LORA_TARGET_MODULES))
        self.backbone = get_peft_model(self.backbone, lora_cfg)
        self.lora_enabled = True
        self.lora_merged = False
        self.lora_r = r
        self.lora_alpha = alpha

    def merge_lora(self) -> None:
        """将 LoRA 适配层权重折叠回冻结主干，消除推理期适配器开销（SPEC §13.2）。"""
        if not self.lora_enabled:
            return
        assert isinstance(self.backbone, PeftModel)
        self.backbone = self.backbone.merge_and_unload()
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.lora_enabled = False
        self.lora_merged = True

    def enable_gradient_checkpointing(self) -> None:
        """为 ViT 主干启用非重入梯度检查点，降低 M6 在线 LoRA 训练激活显存。"""
        base = self.backbone.get_base_model() if isinstance(self.backbone, PeftModel) else self.backbone
        base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})

    def lora_parameters(self) -> list[nn.Parameter]:
        """返回所有可训练的 LoRA 参数列表。"""
        if not self.lora_enabled:
            raise RuntimeError("未启用 LoRA，不存在可训练的 LoRA 参数")
        return [param for param in self.parameters() if param.requires_grad]

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        """仅导出 LoRA 适配层权重（CPU 拷贝），避免 checkpoint 重复保存整个预训练主干。"""
        if not self.lora_enabled:
            raise RuntimeError("未启用 LoRA，不能导出 lora_state_dict")
        return {name: param.detach().cpu().clone() for name, param in self.named_parameters() if param.requires_grad}

    def load_lora_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        """严格校验键集合并加载 LoRA 适配层权重。"""
        if not self.lora_enabled:
            raise RuntimeError("未启用 LoRA，不能加载 lora_state_dict")
        trainable = {name: param for name, param in self.named_parameters() if param.requires_grad}
        expected = set(trainable)
        actual = set(state)
        if actual != expected:
            raise ValueError(f"LoRA 权重键不匹配：缺少 {sorted(expected - actual)}，多余 {sorted(actual - expected)}")
        with torch.no_grad():
            for name, param in trainable.items():
                param.copy_(state[name].to(device=param.device, dtype=param.dtype))

    def encoder_meta(self) -> dict[str, int | float | bool | str]:
        return {
            "id": self.encoder_id,
            "revision": self.revision,
            "res": self.input_res,
            "patch_size": self.patch_size,
            "pool_2x2": self.pool_2x2,
            "num_patches": self.num_patches,
            "embed_dim": self.embed_dim,
            "lora_enabled": self.lora_enabled,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
        }
