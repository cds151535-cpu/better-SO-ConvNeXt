"""低分辨率全局 Transformer 旁路模块。

核心 Transformer 编码器组件直接移植自本地源码：
  D:\\git\\pytorch-transformer\\model.py
  (LayerNormalization, FeedForwardBlock, ResidualConnection,
   MultiHeadAttentionBlock, EncoderBlock, Encoder)

适配 2D 光学/SAR 模板匹配双分辨率输入 (Opt 256x256 / SAR 128x128)：
  1. 8× 空间下采样（Opt -> 32x32, L=1024；SAR -> 16x16, L=256）
  2. 2D 正余弦位置编码（按当前特征图 H', W' 动态生成，兼容任意尺寸）
  3. 轻量 Transformer Encoder（默认 2 层，d_model=48, heads=4, d_ff=96）
  4. 双线性上采样回原分辨率，经零初始化可学习门控 gamma 残差融合回 CNN 主干
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNormalization(nn.Module):
    def __init__(self, features: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias


class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.dropout(F.gelu(self.linear_1(x))))


class ResidualConnection(nn.Module):
    def __init__(self, features: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(features)

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        return x + self.dropout(sublayer(self.norm(x)))


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h == 0, "d_model is not divisible by h"

        self.d_k = d_model // h
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        attention_scores = attention_scores.softmax(dim=-1)
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        return (attention_scores @ value), attention_scores

    def forward(self, q, k, v, mask=None):
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        x, _ = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)
        return self.w_o(x)


class EncoderBlock(nn.Module):
    def __init__(
        self,
        features: int,
        self_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList(
            [ResidualConnection(features, dropout) for _ in range(2)]
        )

    def forward(self, x: torch.Tensor, src_mask=None) -> torch.Tensor:
        x = self.residual_connections[0](
            x, lambda t: self.self_attention_block(t, t, t, src_mask)
        )
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x


class Encoder(nn.Module):
    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


def build_2d_sincos_pos_embed(h: int, w: int, dim: int, device, dtype) -> torch.Tensor:
    """生成 (1, h*w, dim) 的 2D 正余弦位置编码，适配任意特征图尺寸。"""
    assert dim % 4 == 0, f"2D sincos pos embed requires dim % 4 == 0, got {dim}"
    half_dim = dim // 2
    quarter_dim = dim // 4

    div_term = torch.exp(
        torch.arange(0, quarter_dim, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / quarter_dim)
    )
    pos_y = torch.arange(h, device=device, dtype=torch.float32).unsqueeze(1) * div_term
    pos_x = torch.arange(w, device=device, dtype=torch.float32).unsqueeze(1) * div_term

    pe_y = torch.cat([torch.sin(pos_y), torch.cos(pos_y)], dim=1)  # (h, half_dim)
    pe_x = torch.cat([torch.sin(pos_x), torch.cos(pos_x)], dim=1)  # (w, half_dim)

    pe_2d = torch.cat(
        [
            pe_y.unsqueeze(1).expand(h, w, half_dim),
            pe_x.unsqueeze(0).expand(h, w, half_dim),
        ],
        dim=-1,
    )
    return pe_2d.reshape(1, h * w, dim).to(dtype=dtype)


class LowResTransformerBypass(nn.Module):
    """局部高分辨率 CNN + 低分辨率全局 Transformer 旁路。

    输入 x: (B, in_channels, H, W)
    流程: AvgPool(scale) -> 1x1(C->d_model) -> +2D SinCos PE -> Encoder(N layers)
          -> 1x1(d_model->C) -> Bilinear Upsample(H, W) -> x + gamma * ctx
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int = 48,
        num_layers: int = 2,
        num_heads: int = 4,
        d_ff: int = 96,
        downsample_factor: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.downsample_factor = downsample_factor

        self.down = nn.AvgPool2d(kernel_size=downsample_factor, stride=downsample_factor)
        self.in_proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=False)

        encoder_blocks = nn.ModuleList(
            [
                EncoderBlock(
                    embed_dim,
                    MultiHeadAttentionBlock(embed_dim, num_heads, dropout),
                    FeedForwardBlock(embed_dim, d_ff, dropout),
                    dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.encoder = Encoder(embed_dim, encoder_blocks)
        self.out_proj = nn.Conv2d(embed_dim, in_channels, kernel_size=1, bias=False)
        # 零初始化残差门控（nn.Parameter，不受 train.init_weights 覆盖）
        self.gamma = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        low = self.in_proj(self.down(x))  # (B, embed_dim, H', W')
        _, D, Hp, Wp = low.shape

        tokens = low.flatten(2).transpose(1, 2)  # (B, Hp*Wp, D)
        pos = build_2d_sincos_pos_embed(Hp, Wp, D, tokens.device, tokens.dtype)
        tokens = self.encoder(tokens + pos, mask=None)

        ctx = tokens.transpose(1, 2).contiguous().view(B, D, Hp, Wp)
        ctx = self.out_proj(ctx)
        ctx = F.interpolate(ctx, size=(H, W), mode="bilinear", align_corners=False)
        return x + self.gamma * ctx
