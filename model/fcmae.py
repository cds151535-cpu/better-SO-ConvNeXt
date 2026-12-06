# =============================================================================
# FCMAE 自监督预训练模块
#
# 基于官方 Meta ConvNeXt V2 源码 (ConvNeXt-V2/models/fcmae.py) 改编，适配无
# MinkowskiEngine 的纯 PyTorch 全分辨率稠密骨干 SOConvNeXt（含 WTConv）：
#   - 保留官方 FCMAE 的核心接口与流程：
#       gen_random_mask / upsample_mask / patchify / unpatchify /
#       forward_encoder / forward_decoder / forward_loss(仅在被掩码 patch 上算 MSE)
#   - 编码前做与 RMSO_ConvNeXt 一致的逐样本标准化 (input_norm)，保证预训练与
#     下游匹配微调的输入分布严格一致
#   - 编码器输出 SOConvNeXt.forward_features(x)（ASPP 前的 128 通道多级融合特征），
#     用官方同款轻量 ConvNeXtV2 Block 作为解码器重构被掩码的原始像素
#   - DualFCMAE 同时对 ResNet_Opt（光学）与 ResNet_Sar（SAR）双分支做自监督预训练，
#     预训练结束后直接导出完整 RMSO_ConvNeXt 骨干权重供微调加载
# =============================================================================

import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

from .RMSO_ConvNeXt import Block, LayerNorm, RMSO_ConvNeXt


def _sample_norm(x: torch.Tensor) -> torch.Tensor:
    """与 RMSO_ConvNeXt.input_norm 完全一致的逐样本标准化。"""
    flat = x.contiguous().view(x.size(0), -1)
    mp = torch.mean(flat, dim=1)
    sp = torch.std(flat, dim=1) + 1e-7
    return (
        x - mp.detach().view(-1, 1, 1, 1)
    ) / sp.detach().view(-1, 1, 1, 1)


class FCMAE(nn.Module):
    """Fully Convolutional Masked Autoencoder adapted from ConvNeXt V2 for SOConvNeXt.

    参数：
      encoder            单分支 SOConvNeXt 骨干（ResNet_Opt 或 ResNet_Sar）
      in_chans           输入通道数（默认 1，灰度图）
      decoder_depth      轻量解码器 ConvNeXt V2 Block 数（官方默认 1）
      decoder_embed_dim  解码器通道数（默认 128，与 SO-Large/WT 的 x3 通道一致）
      patch_size         随机掩码块尺寸（默认 16，适配 128×128 / 256×256）
      mask_ratio         掩码比例（官方默认 0.6）
      norm_pix_loss      是否在每个 patch 内对目标像素做归一化（MAE/ConvNeXt V2 推荐 True）
    """

    def __init__(
        self,
        encoder: nn.Module,
        in_chans: int = 1,
        decoder_depth: int = 1,
        decoder_embed_dim: int = 128,
        patch_size: int = 16,
        mask_ratio: float = 0.6,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.decoder_embed_dim = decoder_embed_dim
        self.decoder_depth = decoder_depth
        self.norm_pix_loss = norm_pix_loss

        # 编码器（外部传入，直接共享 SOConvNeXt 权重）
        self.encoder = encoder
        enc_out_dim = encoder.dims[3] + encoder.dims[1]

        # 解码器投影 + 可学习 mask_token（沿用官方 FCMAE 结构）
        self.proj = nn.Conv2d(
            in_channels=enc_out_dim,
            out_channels=decoder_embed_dim,
            kernel_size=1,
        )
        self.mask_token = nn.Parameter(torch.zeros(1, decoder_embed_dim, 1, 1))
        self.decoder = nn.Sequential(
            *[
                Block(
                    in_channels=decoder_embed_dim,
                    out_channels=decoder_embed_dim,
                    drop_path=0.0,
                    wt_levels=0,
                )
                for _ in range(decoder_depth)
            ]
        )
        # 全分辨率像素预测头：直接输出 (B, in_chans, H, W)
        self.pred = nn.Conv2d(
            in_channels=decoder_embed_dim,
            out_channels=in_chans,
            kernel_size=1,
        )

        self._init_decoder_weights()

    def _init_decoder_weights(self):
        """只初始化解码器新增层，不破坏已初始化好的 encoder 权重。"""
        for mod in (self.proj, self.decoder, self.pred):
            for m in mod.modules():
                if isinstance(m, nn.Conv2d):
                    w = m.weight.data
                    trunc_normal_(w.view([w.shape[0], -1]), std=0.02)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, (nn.LayerNorm, LayerNorm)):
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                    if m.weight is not None:
                        nn.init.constant_(m.weight, 1.0)
        torch.nn.init.normal_(self.mask_token, std=0.02)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """imgs: (N, C, H, W) -> (N, L, patch_size**2 * C)"""
        p = self.patch_size
        c = self.in_chans
        assert imgs.shape[2] % p == 0 and imgs.shape[3] % p == 0
        h = imgs.shape[2] // p
        w = imgs.shape[3] // p
        x = imgs.reshape(imgs.shape[0], c, h, p, w, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(imgs.shape[0], h * w, p * p * c)

    def unpatchify(self, x: torch.Tensor, h_patches: int = None, w_patches: int = None) -> torch.Tensor:
        """x: (N, L, patch_size**2 * C) -> (N, C, H, W)"""
        p = self.patch_size
        c = self.in_chans
        if h_patches is None or w_patches is None:
            h_patches = w_patches = int(x.shape[1] ** 0.5)
        assert h_patches * w_patches == x.shape[1]
        x = x.reshape(x.shape[0], h_patches, w_patches, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h_patches * p, w_patches * p)

    def gen_random_mask(self, x: torch.Tensor, mask_ratio: float) -> torch.Tensor:
        """生成 patch 级二值掩码 (N, L)：0 表示保留，1 表示掩码遮挡。"""
        n, _, h, w = x.shape
        l = (h // self.patch_size) * (w // self.patch_size)
        len_keep = int(l * (1.0 - mask_ratio))

        noise = torch.randn(n, l, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        mask = torch.ones([n, l], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return mask

    def upsample_mask(self, mask: torch.Tensor, h_patches: int, w_patches: int) -> torch.Tensor:
        """把 patch 级掩码 (N, L) 上采样到像素级 (N, 1, H, W)。"""
        p = self.patch_size
        m = mask.reshape(-1, h_patches, w_patches)
        m = m.repeat_interleave(p, dim=1).repeat_interleave(p, dim=2)
        return m.unsqueeze(1)

    def forward_encoder(self, imgs: torch.Tensor, mask_ratio: float):
        x_norm = _sample_norm(imgs)
        mask = self.gen_random_mask(x_norm, mask_ratio)
        h_p = x_norm.shape[2] // self.patch_size
        w_p = x_norm.shape[3] // self.patch_size
        pixel_mask = self.upsample_mask(mask, h_p, w_p).type_as(x_norm)
        # 仅保留可见 patch，被遮挡区域置零（模拟全卷积稀疏掩码输入）
        x_masked = x_norm * (1.0 - pixel_mask)
        feat = self.encoder.forward_features(x_masked)
        return feat, mask, pixel_mask, x_norm

    def forward_decoder(self, feat: torch.Tensor, pixel_mask: torch.Tensor) -> torch.Tensor:
        x = self.proj(feat)
        pm = pixel_mask.type_as(x)
        mask_token = self.mask_token.expand_as(x)
        x = x * (1.0 - pm) + mask_token * pm
        x = self.decoder(x)
        pred = self.pred(x)
        return pred

    def forward_loss(self, target_imgs: torch.Tensor, pred_imgs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """在 FP32 下计算被掩码 patch 上的 MSE 重构损失（与官方 FCMAE 一致）。"""
        target = self.patchify(target_imgs.float())
        pred = self.patchify(pred_imgs.float())
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6).sqrt()
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # (N, L)
        mask = mask.float()
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)

    def forward(self, imgs: torch.Tensor, mask_ratio: float = None):
        mr = self.mask_ratio if mask_ratio is None else mask_ratio
        feat, mask, pixel_mask, x_norm = self.forward_encoder(imgs, mr)
        pred = self.forward_decoder(feat, pixel_mask)
        loss = self.forward_loss(x_norm, pred, mask)
        return loss, pred, mask


class DualFCMAE(nn.Module):
    """同时预训练 RMSO_ConvNeXt 的光学分支与 SAR 分支的封装模型。"""

    def __init__(
        self,
        backbone: RMSO_ConvNeXt = None,
        num_features: int = 8,
        decoder_depth: int = 1,
        decoder_embed_dim: int = 128,
        patch_size: int = 16,
        mask_ratio: float = 0.6,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        self.backbone = backbone if backbone is not None else RMSO_ConvNeXt(num_features=num_features)
        self.opt_fcmae = FCMAE(
            encoder=self.backbone.ResNet_Opt,
            in_chans=1,
            decoder_depth=decoder_depth,
            decoder_embed_dim=decoder_embed_dim,
            patch_size=patch_size,
            mask_ratio=mask_ratio,
            norm_pix_loss=norm_pix_loss,
        )
        self.sar_fcmae = FCMAE(
            encoder=self.backbone.ResNet_Sar,
            in_chans=1,
            decoder_depth=decoder_depth,
            decoder_embed_dim=decoder_embed_dim,
            patch_size=patch_size,
            mask_ratio=mask_ratio,
            norm_pix_loss=norm_pix_loss,
        )

    def forward(self, opt: torch.Tensor, sar: torch.Tensor, mask_ratio: float = None):
        loss_opt, pred_opt, mask_opt = self.opt_fcmae(opt, mask_ratio=mask_ratio)
        loss_sar, pred_sar, mask_sar = self.sar_fcmae(sar, mask_ratio=mask_ratio)
        loss = 0.5 * (loss_opt + loss_sar)
        return loss, loss_opt, loss_sar
