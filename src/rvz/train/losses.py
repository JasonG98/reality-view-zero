"""各训练阶段损失函数（ARCH §3 规则 4：train 自行引用 lpips，不依赖 evaluate）。"""

from typing import Protocol

import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F

from rvz.config import MeanFlowVariant
from rvz.device import autocast_ctx
from rvz.models.aux import CrossCamPredictor
from rvz.models.generator import Generator, GeneratorCondition, add_prev_noise, math_attention_ctx


class LpipsFn(Protocol):
    """感知损失调用协议，支持在默认离线测试中注入轻量替身。"""

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor: ...


class TeacherEncodeFn(Protocol):
    """M6 跨相机自监督冻结教师编码协议：输入 `(B, 3, H, W)` 返回 `(B, N, C)`。"""

    def __call__(self, rgb: torch.Tensor) -> torch.Tensor: ...


class LpipsLoss(nn.Module):
    """封装 VGG LPIPS；显式关闭 autocast 在 fp32 下计算感知距离，骨干参数保持冻结。"""

    def __init__(self) -> None:
        super().__init__()
        self.net = lpips.LPIPS(net="vgg", verbose=False)
        self.net.requires_grad_(False)
        self.net.eval()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        assert pred.shape == target.shape and pred.ndim == 4 and pred.shape[1] == 3
        self.net.eval()
        # 显式关闭外层 autocast，防止 CUDA bf16 把 VGG 卷积降精度导致 LPIPS 量化失真。
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            score: torch.Tensor = self.net(pred.float(), target.float())
        return score.mean()


def sample_fm_inputs(
    x1: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按线性插值 `x_t = (1 - t) x_0 + t x_1` 构造 Flow Matching 带噪输入与时间步 `t ~ U(0, 1)`。"""
    assert x1.ndim == 4 and x1.shape[1] == 3, f"x1 形状应为 (B,3,H,W)，实际 {tuple(x1.shape)}"
    batch = x1.shape[0]
    device = x1.device
    if generator is not None and generator.device != device:
        t = torch.rand((batch,), generator=generator, device=generator.device, dtype=torch.float32).to(device)
        noise = torch.randn(x1.shape, generator=generator, device=generator.device, dtype=torch.float32).to(device)
    else:
        t = torch.rand((batch,), generator=generator, device=device, dtype=torch.float32)
        noise = torch.randn(x1.shape, generator=generator, device=device, dtype=torch.float32)
    t_view = t.view(batch, 1, 1, 1)
    x_t = (1.0 - t_view) * noise + t_view * x1.float()
    return x_t, t


def x_prediction_loss_breakdown(
    x_hat: torch.Tensor,
    x1: torch.Tensor,
    *,
    lpips_fn: LpipsFn | None = None,
    lpips_weight: float = 0.0,
) -> tuple[torch.Tensor, float, float]:
    """返回 `(总损失, mse 标量, lpips 标量)`，供 regress 与 fm 的 x-prediction 共用。"""
    assert x_hat.shape == x1.shape and x_hat.ndim == 4 and x_hat.shape[1] == 3, (
        f"损失输入形状不匹配：x_hat={tuple(x_hat.shape)}, x1={tuple(x1.shape)}"
    )
    if lpips_weight < 0.0:
        raise ValueError(f"lpips_weight 必须非负：{lpips_weight}")
    x_hat_f = x_hat.float()
    x1_f = x1.float()
    mse = F.mse_loss(x_hat_f, x1_f)
    if lpips_fn is not None and lpips_weight > 0.0:
        perceptual = lpips_fn(x_hat_f, x1_f).mean()
        total = mse + lpips_weight * perceptual
        return total, float(mse.detach().item()), float(perceptual.detach().item())
    return mse, float(mse.detach().item()), 0.0


def regress_loss_breakdown(
    x_hat: torch.Tensor,
    x1: torch.Tensor,
    *,
    lpips_fn: LpipsFn | None = None,
    lpips_weight: float = 0.0,
) -> tuple[torch.Tensor, float, float]:
    """返回 `(总损失, mse 标量, lpips 标量)`，避免训练日志重复计算 LPIPS。"""
    return x_prediction_loss_breakdown(x_hat, x1, lpips_fn=lpips_fn, lpips_weight=lpips_weight)


def loss_regress(
    x_hat: torch.Tensor,
    x1: torch.Tensor,
    *,
    lpips_fn: LpipsFn | None = None,
    lpips_weight: float = 0.0,
) -> torch.Tensor:
    """SPEC §6.1 regress 阶段损失：MSE + λ·LPIPS。"""
    total, _, _ = x_prediction_loss_breakdown(x_hat, x1, lpips_fn=lpips_fn, lpips_weight=lpips_weight)
    return total


def sample_prev_condition(
    prev_rgb: torch.Tensor,
    *,
    noise_max: float,
    p_drop_prev: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """为 `fm_rec` 训练采样加噪后的上一步图像、噪声强度 `s ~ U(0, noise_max)` 与有效掩码。"""
    assert prev_rgb.ndim == 4 and prev_rgb.shape[1] == 3
    if not 0.0 <= noise_max <= 1.0:
        raise ValueError(f"noise_max 必须在 [0, 1] 内：{noise_max}")
    if not 0.0 <= p_drop_prev < 1.0:
        raise ValueError(f"p_drop_prev 必须在 [0, 1) 内：{p_drop_prev}")
    batch = prev_rgb.shape[0]
    device = prev_rgb.device
    if generator is not None and generator.device != device:
        noise_level = torch.rand((batch,), generator=generator, device=generator.device, dtype=torch.float32).to(device)
        keep_probs = torch.rand((batch,), generator=generator, device=generator.device, dtype=torch.float32).to(device)
    else:
        noise_level = torch.rand((batch,), generator=generator, device=device, dtype=torch.float32)
        keep_probs = torch.rand((batch,), generator=generator, device=device, dtype=torch.float32)
    noise_level = noise_level * noise_max
    prev_noisy = add_prev_noise(prev_rgb, noise_level, generator=generator)
    prev_mask = keep_probs >= p_drop_prev
    # 被丢弃样本除经 attention mask 遮蔽外同步清零，彻底杜绝任何信息泄漏。
    if not bool(prev_mask.all().item()):
        keep_f = prev_mask.view(batch, 1, 1, 1).float()
        prev_noisy = prev_noisy * keep_f
        noise_level = torch.where(prev_mask, noise_level, torch.ones_like(noise_level))
    return prev_noisy, noise_level, prev_mask


def loss_fm(
    gen: Generator,
    x1: torch.Tensor,
    cond: GeneratorCondition,
    *,
    lpips_fn: LpipsFn | None = None,
    lpips_weight: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """SPEC §6.1 fm / fm_rec 阶段损失：线性插值构造 x_t，在 x 空间计算 MSE + λ·LPIPS。"""
    x_t, t = sample_fm_inputs(x1, generator=generator)
    x_hat = gen(
        x_t,
        t,
        cond.ctx_feats,
        cond.rays_ctx,
        cond.rays_tgt,
        prev=cond.prev,
        rays_prev=cond.rays_prev,
        prev_noise=cond.prev_noise,
        prev_mask=cond.prev_mask,
    )
    total, _, _ = x_prediction_loss_breakdown(x_hat, x1, lpips_fn=lpips_fn, lpips_weight=lpips_weight)
    return total


def _rand_on_device(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if generator is not None and generator.device != device:
        return torch.rand(shape, generator=generator, device=generator.device, dtype=torch.float32).to(device)
    return torch.rand(shape, generator=generator, device=device, dtype=torch.float32)


def _randn_on_device(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if generator is not None and generator.device != device:
        return torch.randn(shape, generator=generator, device=generator.device, dtype=torch.float32).to(device)
    return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)


def sample_meanflow_times(
    batch: int,
    device: torch.device,
    *,
    flow_ratio: float = 0.5,
    t_eps: float = 0.05,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """采样 MeanFlow 区间起点 `t` 与终点 `r`，满足 `0 <= t <= r <= 1` 且 `t <= 1 - t_eps`。"""
    if batch <= 0:
        raise ValueError(f"batch 必须为正整数：{batch}")
    if not 0.0 <= flow_ratio < 1.0:
        raise ValueError(f"flow_ratio 必须在 [0, 1) 内：{flow_ratio}")
    if not 0.0 < t_eps < 0.5:
        raise ValueError(f"t_eps 必须在 (0, 0.5) 内：{t_eps}")

    t_max = 1.0 - t_eps
    u1 = _rand_on_device((batch,), device=device, generator=generator)
    u2 = _rand_on_device((batch,), device=device, generator=generator)
    t_mf = torch.minimum(u1, u2) * t_max
    r_mf = torch.maximum(u1, u2)

    t_diag = _rand_on_device((batch,), device=device, generator=generator) * t_max
    is_fm = _rand_on_device((batch,), device=device, generator=generator) < flow_ratio
    t = torch.where(is_fm, t_diag, t_mf)
    r = torch.where(is_fm, t_diag, r_mf)
    return t, r


def _slice_condition(cond: GeneratorCondition, mask: torch.Tensor) -> GeneratorCondition:
    return GeneratorCondition(
        ctx_feats=cond.ctx_feats[mask].float(),
        rays_ctx=cond.rays_ctx[mask].float(),
        rays_tgt=cond.rays_tgt[mask].float(),
        prev=cond.prev[mask].float() if cond.prev is not None else None,
        rays_prev=cond.rays_prev[mask].float() if cond.rays_prev is not None else None,
        prev_noise=cond.prev_noise[mask].float() if cond.prev_noise is not None else None,
        prev_mask=cond.prev_mask[mask] if cond.prev_mask is not None else None,
    )


def _estimate_du_dt_pmf(
    gen: Generator,
    x_sub: torch.Tensor,
    t_sub: torch.Tensor,
    r_sub: torch.Tensor,
    v_sub: torch.Tensor,
    cond_sub: GeneratorCondition,
    cam_mask_sub: torch.Tensor | None,
) -> torch.Tensor:
    """pMF 路径：在 no_grad + fp32 + 数学注意力下用 torch.func.jvp 计算全导数 du/dt。"""
    params_and_buffers: dict[str, torch.Tensor] = {
        name: param.detach().float() for name, param in gen.named_parameters()
    }
    params_and_buffers.update({name: buf.detach() for name, buf in gen.named_buffers()})

    def _u_fn(x_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
        x_hat_in: torch.Tensor = torch.func.functional_call(
            gen,
            params_and_buffers,
            args=(x_in, t_in, cond_sub.ctx_feats, cond_sub.rays_ctx, cond_sub.rays_tgt),
            kwargs={
                "r": r_sub,
                "prev": cond_sub.prev,
                "rays_prev": cond_sub.rays_prev,
                "prev_noise": cond_sub.prev_noise,
                "prev_mask": cond_sub.prev_mask,
                "use_math_attn": True,
                "cam_mask": cam_mask_sub,
            },
        )
        return (x_hat_in.float() - x_in.float()) / (1.0 - t_in.float()).view(-1, 1, 1, 1)

    with torch.no_grad(), torch.amp.autocast(device_type=x_sub.device.type, enabled=False), math_attention_ctx(True):
        _, du_dt = torch.func.jvp(
            _u_fn,
            (x_sub.float(), t_sub.float()),
            (v_sub.float(), torch.ones_like(t_sub, dtype=torch.float32)),
        )
    return du_dt.detach()


def _estimate_x_target_emf(
    gen: Generator,
    x1_sub: torch.Tensor,
    noise_sub: torch.Tensor,
    t_sub: torch.Tensor,
    r_sub: torch.Tensor,
    v_sub: torch.Tensor,
    cond_sub: GeneratorCondition,
    cam_mask_sub: torch.Tensor | None,
    *,
    emf_alpha: float,
) -> tuple[torch.Tensor, float]:
    """EMF 路径（免 JVP）：基于流映射半群恒等式用单步欧拉推进与凸组合构造像素空间 x_1 目标。"""
    with torch.no_grad(), torch.amp.autocast(device_type=x1_sub.device.type, enabled=False):
        x1_f = x1_sub.float()
        noise_f = noise_sub.float()
        t_f = t_sub.float()
        r_f = r_sub.float()
        v_f = v_sub.float()

        # 取中间时刻 s = t + alpha * (r - t) ∈ (t, r)；由线性插值路径，欧拉步 x_t + (s - t) * v_c 精确等于 x_s。
        s = t_f + emf_alpha * (r_f - t_f)
        s_v = s.view(-1, 1, 1, 1)
        x_s = (1.0 - s_v) * noise_f + s_v * x1_f
        x_hat_s = gen(
            x_s,
            s,
            cond_sub.ctx_feats,
            cond_sub.rays_ctx,
            cond_sub.rays_tgt,
            r=r_f,
            prev=cond_sub.prev,
            rays_prev=cond_sub.rays_prev,
            prev_noise=cond_sub.prev_noise,
            prev_mask=cond_sub.prev_mask,
            cam_mask=cam_mask_sub,
        )
        u_s = (x_hat_s.float() - x_s) / (1.0 - s_v)
        # 半群凸组合 u_tgt = alpha * v_c + (1 - alpha) * u_s 换算回 x 空间：
        # x_t + (1 - t) * u_tgt = x_1 + (1 - t) * (1 - alpha) * (u_s - v_c)，永远有界且无需微小 Δt 除法。
        delta_u = u_s - v_f
        x_target = x1_f + ((1.0 - t_f).view(-1, 1, 1, 1) * (1.0 - emf_alpha)) * delta_u
        eff_du = ((1.0 - emf_alpha) * delta_u) / (r_f - t_f).clamp(min=1e-4).view(-1, 1, 1, 1)
        eff_du_rms = float(eff_du.square().mean().sqrt().item())
        return x_target.detach(), eff_du_rms


def temporal_diff_loss(
    x_hat: torch.Tensor,
    x1: torch.Tensor,
    prev_pred_clean: torch.Tensor,
    prev_gt_clean: torch.Tensor,
    prev_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """对齐预测相对自回归前帧的变化量与真值帧间差分，抑制滚动闪烁（M10）。"""
    diff_err = ((x_hat.float() - prev_pred_clean.detach().float()) - (x1.float() - prev_gt_clean.float())).abs()
    if prev_mask is None:
        return diff_err.mean()
    return diff_err[prev_mask].mean() if bool(prev_mask.any().item()) else diff_err.sum() * 0.0


def meanflow_loss_breakdown(
    gen: Generator,
    x1: torch.Tensor,
    cond: GeneratorCondition,
    *,
    variant: MeanFlowVariant = "pmf",
    flow_ratio: float = 0.5,
    t_eps: float = 0.05,
    emf_alpha: float = 0.5,
    adaptive_p: float = 1.0,
    adaptive_c: float = 0.05,
    lpips_fn: LpipsFn | None = None,
    lpips_weight: float = 0.0,
    generator: torch.Generator | None = None,
    prev_pred_clean: torch.Tensor | None = None,
    prev_gt_clean: torch.Tensor | None = None,
    temporal_diff_weight: float = 0.0,
) -> tuple[torch.Tensor, float, float, float]:
    """SPEC §6.2 MeanFlow 损失（`pmf`/`emf`），返回 `(总损失, mse, lpips, du_rms)`。"""
    assert x1.ndim == 4 and x1.shape[1] == 3, f"x1 形状应为 (B,3,H,W)，实际 {tuple(x1.shape)}"
    if variant not in ("pmf", "emf"):
        raise ValueError(f"不支持的 MeanFlow 变体：{variant!r}")
    if lpips_weight < 0.0:
        raise ValueError(f"lpips_weight 必须非负：{lpips_weight}")
    if temporal_diff_weight < 0.0:
        raise ValueError(f"temporal_diff_weight 必须非负：{temporal_diff_weight}")
    if not 0.0 < emf_alpha < 1.0:
        raise ValueError(f"emf_alpha 必须在 (0, 1) 内：{emf_alpha}")
    if not 0.0 <= adaptive_p <= 1.0:
        raise ValueError(f"adaptive_p 必须在 [0, 1] 内：{adaptive_p}")
    if adaptive_c <= 0.0:
        raise ValueError(f"adaptive_c 必须为正数：{adaptive_c}")

    batch = x1.shape[0]
    device = x1.device
    x1_f = x1.float()
    t, r = sample_meanflow_times(batch, device, flow_ratio=flow_ratio, t_eps=t_eps, generator=generator)
    noise = _randn_on_device(x1.shape, device=device, generator=generator)
    t_view = t.view(batch, 1, 1, 1)
    x_t = (1.0 - t_view) * noise + t_view * x1_f
    v_c = x1_f - noise

    # 预先采样固定相机掩码，保证主前向与子批次 JVP/半群前向使用完全一致的条件子集。
    cam_mask = gen.sample_camera_mask(batch, device, generator)
    with autocast_ctx(device):
        x_hat = gen(
            x_t,
            t,
            cond.ctx_feats,
            cond.rays_ctx,
            cond.rays_tgt,
            r=r,
            prev=cond.prev,
            rays_prev=cond.rays_prev,
            prev_noise=cond.prev_noise,
            prev_mask=cond.prev_mask,
            cam_mask=cam_mask,
        )

    mf_mask = r > t
    x_target = x1_f.clone()
    du_rms = 0.0
    if bool(mf_mask.any().item()):
        cond_sub = _slice_condition(cond, mf_mask)
        cam_mask_sub = cam_mask[mf_mask] if cam_mask is not None else None
        x_sub = x_t[mf_mask]
        t_sub = t[mf_mask]
        r_sub = r[mf_mask]
        v_sub = v_c[mf_mask]
        if variant == "pmf":
            du_dt_sub = _estimate_du_dt_pmf(gen, x_sub, t_sub, r_sub, v_sub, cond_sub, cam_mask_sub)
            factor_sub = ((1.0 - t_sub) * (r_sub - t_sub)).view(-1, 1, 1, 1)
            x_target[mf_mask] = (x1_f[mf_mask] + factor_sub * du_dt_sub).detach()
            du_rms = float(du_dt_sub.square().mean().sqrt().item())
        else:
            x_tgt_sub, du_rms = _estimate_x_target_emf(
                gen,
                x1_f[mf_mask],
                noise[mf_mask],
                t_sub,
                r_sub,
                v_sub,
                cond_sub,
                cam_mask_sub,
                emf_alpha=emf_alpha,
            )
            x_target[mf_mask] = x_tgt_sub

    x_target = x_target.detach()
    x_hat_f = x_hat.float()
    per_sample_mse = (x_hat_f - x_target).square().mean(dim=(1, 2, 3))
    # 尺度归一化自适应权重 w = (c / (e + c))^p：正常误差保持权重 ~1 与 LPIPS 对齐，离群 JVP 尖峰自动压权防发散。
    if adaptive_p > 0.0:
        weight = (adaptive_c / (per_sample_mse.detach() + adaptive_c)).pow(adaptive_p)
        mse = (weight * per_sample_mse).mean()
    else:
        mse = per_sample_mse.mean()

    if lpips_fn is not None and lpips_weight > 0.0:
        perceptual = lpips_fn(x_hat_f, x1_f).mean()
        total = mse + lpips_weight * perceptual
        lpips_scalar = float(perceptual.detach().item())
    else:
        total = mse
        lpips_scalar = 0.0

    if temporal_diff_weight > 0.0 and prev_pred_clean is not None and prev_gt_clean is not None:
        total = total + temporal_diff_weight * temporal_diff_loss(
            x_hat_f, x1_f, prev_pred_clean, prev_gt_clean, cond.prev_mask
        )

    return total, float(mse.detach().item()), lpips_scalar, du_rms


def loss_meanflow(
    gen: Generator,
    x1: torch.Tensor,
    cond: GeneratorCondition,
    *,
    variant: MeanFlowVariant = "pmf",
    flow_ratio: float = 0.5,
    t_eps: float = 0.05,
    emf_alpha: float = 0.5,
    adaptive_p: float = 1.0,
    adaptive_c: float = 0.05,
    lpips_fn: LpipsFn | None = None,
    lpips_weight: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """SPEC §6.2 MeanFlow 阶段损失入口（ARCH §5.5）。"""
    total, _, _, _ = meanflow_loss_breakdown(
        gen,
        x1,
        cond,
        variant=variant,
        flow_ratio=flow_ratio,
        t_eps=t_eps,
        emf_alpha=emf_alpha,
        adaptive_p=adaptive_p,
        adaptive_c=adaptive_c,
        lpips_fn=lpips_fn,
        lpips_weight=lpips_weight,
        generator=generator,
    )
    return total


def loss_aux_cross_cam(
    predictor: CrossCamPredictor,
    student_feats_t: torch.Tensor,
    rays_ctx_t: torch.Tensor,
    rgb_t: torch.Tensor,
    teacher_encode_fn: TeacherEncodeFn,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """SPEC §6.3 辅助损失：每样本随机丢 1 路相机，用其余 3 路学生特征预测其冻结教师特征。"""
    assert student_feats_t.ndim == 4 and student_feats_t.shape[1] == 4, (
        f"student_feats_t 形状应为 (B,4,N,C)，实际 {tuple(student_feats_t.shape)}"
    )
    batch, _, num_patches, feat_dim = student_feats_t.shape
    assert rays_ctx_t.shape == (batch, 4, num_patches, 6), f"rays_ctx_t 形状异常：{tuple(rays_ctx_t.shape)}"
    assert rgb_t.ndim == 5 and rgb_t.shape[:3] == (batch, 4, 3), f"rgb_t 形状异常：{tuple(rgb_t.shape)}"

    device = student_feats_t.device
    if generator is not None and generator.device != device:
        drop_cam_ids = torch.randint(0, 4, (batch,), generator=generator, device=generator.device).to(device)
    else:
        drop_cam_ids = torch.randint(0, 4, (batch,), generator=generator, device=device)

    all_cams = torch.arange(4, device=device).unsqueeze(0).expand(batch, 4)
    kept_cam_ids = all_cams[all_cams != drop_cam_ids.unsqueeze(1)].view(batch, 3)

    batch_idx = torch.arange(batch, device=device)
    kept_feats = student_feats_t[batch_idx.unsqueeze(1), kept_cam_ids]  # (B, 3, N, C)
    kept_rays = rays_ctx_t[batch_idx.unsqueeze(1), kept_cam_ids]  # (B, 3, N, 6)
    target_rays = rays_ctx_t[batch_idx, drop_cam_ids]  # (B, N, 6)
    dropped_rgb = rgb_t[batch_idx, drop_cam_ids]  # (B, 3, H, W)

    teacher_feats = teacher_encode_fn(dropped_rgb).detach().float()
    assert teacher_feats.shape == (batch, num_patches, feat_dim), (
        f"冻结教师特征形状异常：期望 {(batch, num_patches, feat_dim)}，实际 {tuple(teacher_feats.shape)}"
    )
    with autocast_ctx(device):
        pred_feats = predictor(kept_feats, kept_rays, kept_cam_ids, target_rays, drop_cam_ids)
    pred_norm = F.normalize(pred_feats.float(), dim=-1)
    teacher_norm = F.normalize(teacher_feats, dim=-1)
    # 使用维度无关的余弦距离 (1 - cos_sim) ∈ [0, 2]，避免 MSE 按 C=768 均分后损失过小。
    return (1.0 - (pred_norm * teacher_norm).sum(dim=-1)).mean()
