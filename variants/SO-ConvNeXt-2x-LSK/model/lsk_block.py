"""LSKblock（Large Selective Kernel）模块。

直接移植自本地官方仓库：
  D:\\paper\\LSKNet\\mmrotate\\models\\backbones\\lsknet.py (LSKblock, lines 35-59)

结构：
  x ─> conv0 (5x5 DWConv) ──┬─> conv1 (1x1, C->C/2) ─┐
                            └─> conv_spatial (7x7 d=3 DWConv, 等效 23x23 RF)
                                 └─> conv2 (1x1, C->C/2) ─┤
       concat -> [avg_pool, max_pool] -> 7x7 conv -> sigmoid -> 动态空间加权融合
       -> 1x1 conv (C/2->C) -> 与输入 x 逐元素门控相乘 (x * attn)
"""

import torch
import torch.nn as nn


class LSKblock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2d(
            dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3
        )
        self.conv1 = nn.Conv2d(dim, dim // 2, 1)
        self.conv2 = nn.Conv2d(dim, dim // 2, 1)
        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        self.conv = nn.Conv2d(dim // 2, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn1 = self.conv0(x)
        attn2 = self.conv_spatial(attn1)

        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)

        attn = torch.cat([attn1, attn2], dim=1)
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        agg = torch.cat([avg_attn, max_attn], dim=1)
        sig = self.conv_squeeze(agg).sigmoid()
        attn = (
            attn1 * sig[:, 0, :, :].unsqueeze(1)
            + attn2 * sig[:, 1, :, :].unsqueeze(1)
        )
        attn = self.conv(attn)
        return x * attn
