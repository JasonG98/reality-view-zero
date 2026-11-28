"""M6 自监督跨相机特征预测头：丢弃一路小车相机，用其余 3 路预测其冻结教师特征（SPEC §6.3）。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _AuxCrossBlock(nn.Module):
    """单层跨相机 Cross-Attention + MLP（使用 SDPA 与 QK-Norm）。"""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_q = nn.LayerNorm(dim, eps=1e-6)
        self.norm_kv = nn.LayerNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, dim * 2)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_mlp = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, query_tokens: torch.Tensor, kv_tokens: torch.Tensor) -> torch.Tensor:
        batch, num_q, dim = query_tokens.shape
        num_kv = kv_tokens.shape[1]
        q_in = self.norm_q(query_tokens)
        kv_in = self.norm_kv(kv_tokens)
        query = self.q_norm(self.q_proj(q_in).view(batch, num_q, self.heads, self.head_dim)).transpose(1, 2)
        kv = self.kv_proj(kv_in).view(batch, num_kv, 2, self.heads, self.head_dim)
        key = self.k_norm(kv[:, :, 0]).transpose(1, 2)
        value = kv[:, :, 1].transpose(1, 2)
        attended = F.scaled_dot_product_attention(query, key, value)
        tokens = query_tokens + self.out_proj(attended.transpose(1, 2).reshape(batch, num_q, dim))
        return tokens + self.mlp(self.norm_mlp(tokens))


class CrossCamPredictor(nn.Module):
    """仅在 M6 训练期使用的轻量跨视角特征预测器，推理零开销。"""

    def __init__(
        self,
        feat_dim: int,
        *,
        dim: int = 256,
        depth: int = 2,
        heads: int = 4,
    ) -> None:
        super().__init__()
        if feat_dim <= 0 or dim <= 0 or depth <= 0 or heads <= 0 or dim % heads != 0:
            raise ValueError(
                f"CrossCamPredictor 参数无效：feat_dim={feat_dim}, dim={dim}, depth={depth}, heads={heads}"
            )
        self.feat_dim = feat_dim
        self.dim = dim
        self.depth = depth
        self.heads = heads

        self.feat_proj = nn.Linear(feat_dim, dim)
        self.ray_embed = nn.Sequential(
            nn.Linear(6, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.cam_embed = nn.Parameter(torch.randn(4, dim) * 0.02)
        self.kv_norm = nn.LayerNorm(dim, eps=1e-6)
        self.q_norm = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList([_AuxCrossBlock(dim, heads) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim, eps=1e-6)
        self.out_proj = nn.Linear(dim, feat_dim)

    def forward(
        self,
        kept_feats: torch.Tensor,
        kept_rays: torch.Tensor,
        kept_cam_ids: torch.Tensor,
        target_rays: torch.Tensor,
        target_cam_ids: torch.Tensor,
    ) -> torch.Tensor:
        """由 3 路保留相机特征与射线预测被丢弃相机的 patch 特征 `(B, N, feat_dim)`。"""
        assert kept_feats.ndim == 4 and kept_feats.shape[1] == 3 and kept_feats.shape[3] == self.feat_dim, (
            f"kept_feats 形状应为 (B,3,N,{self.feat_dim})，实际 {tuple(kept_feats.shape)}"
        )
        batch, _, num_patches, _ = kept_feats.shape
        assert kept_rays.shape == (batch, 3, num_patches, 6), (
            f"kept_rays 形状应为 {(batch, 3, num_patches, 6)}，实际 {tuple(kept_rays.shape)}"
        )
        assert kept_cam_ids.shape == (batch, 3), f"kept_cam_ids 形状应为 {(batch, 3)}，实际 {tuple(kept_cam_ids.shape)}"
        assert target_rays.shape == (batch, num_patches, 6), (
            f"target_rays 形状应为 {(batch, num_patches, 6)}，实际 {tuple(target_rays.shape)}"
        )
        assert target_cam_ids.shape == (batch,), (
            f"target_cam_ids 形状应为 {(batch,)}，实际 {tuple(target_cam_ids.shape)}"
        )

        kept_cam_emb = self.cam_embed[kept_cam_ids].unsqueeze(2)  # (B, 3, 1, dim)
        kv_tokens = (self.feat_proj(kept_feats) + self.ray_embed(kept_rays) + kept_cam_emb).reshape(
            batch, 3 * num_patches, self.dim
        )
        kv_tokens = self.kv_norm(kv_tokens)

        tgt_cam_emb = self.cam_embed[target_cam_ids].unsqueeze(1)  # (B, 1, dim)
        q_tokens = self.q_norm(self.ray_embed(target_rays) + tgt_cam_emb)

        for block in self.blocks:
            q_tokens = block(q_tokens, kv_tokens)
        return self.out_proj(self.out_norm(q_tokens))
