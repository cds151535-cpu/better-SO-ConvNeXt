# =============================================================================
# RMSO-ConvNeXt 网络结构
#
# 整体数据流：
#   光学图 (1,256,256) ─┐
#                       ├─> SOConvNeXt(ResNet_Opt) ─┐
#   SAR 图 (1,128,128) ─┤                          ├─> L2 归一化 ─> 特征
#   RM 图  (1,128,128) ─┴─> SOConvNeXt(ResNet_Sar) ─┘
#
# 说明：
#   - 光学与 SAR 是两个「结构相同、参数独立」的分支（不是权重共享的孪生网络）
#   - 干净 SAR 与加噪 SAR(RM) 共用同一个 ResNet_Sar 分支
#   - 特征提取后由外部 fft_match_batch 计算 SSD 相关图，不在网络内部完成匹配
#
# 常用可调参数（改这些会影响精度/速度）：
#   SOConvNeXt.depths      每个 stage 的 Block 数，默认 [1,1,1,1]（越深越强、越慢）
#   SOConvNeXt.dims        各 stage 通道数，默认 [32,32,64,32]
#   SOConvNeXt.num_features 输出特征通道数，默认 8（与 SSD 计算强相关）
#   ASPP.atrous_rates      空洞率，默认 [1,2,3]（控制多尺度感受野）
#   Block 内 dwconv kernel=7 / groups=32、pwconv 扩张倍数 4（ConvNeXt 标准设置）
# =============================================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from timm.models.layers import DropPath


class LayerNorm(nn.Module):
    r"""支持两种数据排布的 LayerNorm。

    - channels_last  : 输入形状 (B, H, W, C)，直接调用 F.layer_norm
    - channels_first : 输入形状 (B, C, H, W)，手动沿通道维归一化
      （本模型各 Block 中使用的是 channels_first）

    参数：
      normalized_shape  被归一化的通道数 C
      eps               防除零（默认 1e-6）
      data_format       "channels_last" 或 "channels_first"
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape), requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(normalized_shape), requires_grad=True)
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise ValueError(f"not support data format '{self.data_format}'")
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            # 标准 LayerNorm（在最后一维=通道上归一化）
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            # 转为 channels_last 调用 PyTorch 融合 F.layer_norm，数学与逐通道均值方差完全等价
            x = x.permute(0, 2, 3, 1)
            x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
            return x.permute(0, 3, 1, 2)


class GlobalResponseNorm(nn.Module):
    """全局响应归一化 (GRN，ConvNeXt V2 提出)。

    作用：在通道维度上做竞争，增强特征多样性、抑制通道冗余。
    与 LayerNorm 的区别：GRN 不做均值方差归一化，只按通道的全局范数重新缩放。
    """

    def __init__(self, dim, eps=1e-6, channels_last=True):
        super().__init__()
        self.eps = eps
        if channels_last:
            self.spatial_dim = (1, 2)
            self.channel_dim = -1
            self.wb_shape = (1, 1, 1, -1)
        else:
            self.spatial_dim = (2, 3)
            self.channel_dim = 1
            self.wb_shape = (1, -1, 1, 1)

        self.weight = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        # 1) 每个通道在空间维上的 L2 范数
        x_g = x.norm(p=2, dim=self.spatial_dim, keepdim=True)
        # 2) 按通道均值归一化（通道间竞争）
        x_n = x_g / (x_g.mean(dim=self.channel_dim, keepdim=True) + self.eps)
        # 3) 残差式缩放：可学习的 weight/bias 控制增强幅度
        out = x + torch.addcmul(self.bias.view(self.wb_shape), self.weight.view(self.wb_shape), x * x_n)
        return out


# =============================================================================
# WTConv：小波卷积（Finder et al., "Wavelet Convolutions for Large Receptive
# Fields", ECCV 2024，官方实现 BGU-CS-VIL/WTConv 的精简移植）
#
# 思路：用 Haar 小波把特征逐级分解为 LL/LH/HL/HH 四个子带（每级分辨率减半），
#      在每一级子带上做小核 depthwise 卷积，再逐级逆小波重建并与原分辨率的
#      base 卷积相加。每多一级，感受野翻倍，而参数只线性增加。
#      - 低频 LL 子带递归分解 → 天然强化低频/形状结构（对弱纹理场景友好）
#      - base_conv 保留全分辨率细节 → 保住像素级定位精度
#      - 小波子带输出乘以可学习缩放（初始化 0.1）→ 训练初期近似原 depthwise，稳定
# Haar 滤波器为固定常数（register_buffer，不参与训练、不被 Kaiming 覆盖）。
# =============================================================================

def _haar_filters(channels):
    """构造 Haar(db1) 分解/重建滤波器，形状 (4*C, 1, 2, 2)。Haar 正交，分解与重建相同。"""
    s = 1.0 / math.sqrt(2.0)
    lo = torch.tensor([s, s])
    hi = torch.tensor([s, -s])
    filt = torch.stack([
        lo[None, :] * lo[:, None],   # LL
        lo[None, :] * hi[:, None],   # 水平高频
        hi[None, :] * lo[:, None],   # 垂直高频
        hi[None, :] * hi[:, None],   # 对角高频
    ], dim=0)                        # (4, 2, 2)
    return filt[:, None].repeat(channels, 1, 1, 1)  # (4C, 1, 2, 2)


class _ScaleModule(nn.Module):
    """逐通道可学习缩放。"""
    def __init__(self, dims, init_scale=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)

    def forward(self, x):
        return self.weight * x


class WTConv2d(nn.Module):
    """小波卷积（depthwise，输入输出通道相同）。

    参数：
      channels     通道数（depthwise，in = out）
      kernel_size  base 卷积与各级小波子带卷积的核大小（论文默认 5）
      wt_levels    小波分解级数；感受野约 kernel_size × 2^wt_levels
                   （需满足 H、W 可被 2^wt_levels 整除，否则自动补零后裁回）
    """
    def __init__(self, channels, kernel_size=5, wt_levels=3, bias=True):
        super().__init__()
        self.channels = channels
        self.wt_levels = wt_levels
        self.register_buffer('wt_filter', _haar_filters(channels), persistent=False)

        # 全分辨率 base 分支（保细节、保定位）
        self.base_conv = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2,
                                   groups=channels, bias=bias)
        self.base_scale = _ScaleModule([1, channels, 1, 1], init_scale=1.0)

        # 每一级小波子带上的 depthwise 卷积（4 个子带一起处理）
        self.wavelet_convs = nn.ModuleList([
            nn.Conv2d(channels * 4, channels * 4, kernel_size, padding=kernel_size // 2,
                      groups=channels * 4, bias=False)
            for _ in range(wt_levels)
        ])
        self.wavelet_scale = nn.ModuleList([
            _ScaleModule([1, channels * 4, 1, 1], init_scale=0.1)
            for _ in range(wt_levels)
        ])

    def _wt(self, x):
        b, c, h, w = x.shape
        y = F.conv2d(x, self.wt_filter.to(x.dtype), stride=2, groups=c)
        return y.reshape(b, c, 4, h // 2, w // 2)

    def _iwt(self, x):
        b, c, _, h2, w2 = x.shape
        y = x.reshape(b, c * 4, h2, w2)
        return F.conv_transpose2d(y, self.wt_filter.to(x.dtype), stride=2, groups=c)

    def forward(self, x):
        ll_levels, h_levels, shapes = [], [], []
        curr_ll = x
        for i in range(self.wt_levels):
            shape = curr_ll.shape
            shapes.append(shape)
            if shape[2] % 2 or shape[3] % 2:
                curr_ll = F.pad(curr_ll, (0, shape[3] % 2, 0, shape[2] % 2))
            coeffs = self._wt(curr_ll)                     # (B, C, 4, H/2, W/2)
            curr_ll = coeffs[:, :, 0]                      # 下一级继续分解 LL
            b, c, _, h2, w2 = coeffs.shape
            tag = coeffs.reshape(b, c * 4, h2, w2)
            tag = self.wavelet_scale[i](self.wavelet_convs[i](tag))
            tag = tag.reshape(b, c, 4, h2, w2)
            ll_levels.append(tag[:, :, 0])
            h_levels.append(tag[:, :, 1:4])

        next_ll = 0
        for i in range(self.wt_levels - 1, -1, -1):
            curr_ll = ll_levels.pop() + next_ll
            curr_h = h_levels.pop()
            shape = shapes.pop()
            next_ll = self._iwt(torch.cat([curr_ll.unsqueeze(2), curr_h], dim=2))
            next_ll = next_ll[:, :, :shape[2], :shape[3]]

        return self.base_scale(self.base_conv(x)) + next_ll


class Block(nn.Module):
    """ConvNeXt 风格残差块。

    内部结构（linear=False，默认卷积版）：
        x ─> 7×7 深度可分离卷积(dwconv, groups=32) ─> LayerNorm
          ─> 1×1 卷积升维(×4) ─> GELU ─> GRN ─> 1×1 卷积降回
          ─> + shortcut（通道数不同时用 1×1 卷积对齐）─> + DropPath ─> 输出

    可调参数：
      kernel_size=7   depthwise 卷积核（7 是 ConvNeXt 的标准感受野）
      groups=32       分组数；需能整除 in_channels/out_channels 等
      ×4              倒瓶颈扩张倍数（pwconv1 到 pwconv2 之间）
      drop_path       随机深度概率（深层 stage 常用更大值，抗过拟合）
      注意：groups=32 与 4 倍扩张是标准配置，改动需同步检查通道整除关系。
    """
    def __init__(self, in_channels, out_channels, drop_path=0., linear=False,
                 wt_levels=0, wt_kernel_size=5):
        super().__init__()
        self.linear = linear

        # 空间建模：
        #   - 通道不变且 wt_levels>0 → WTConv 小波卷积（大感受野 + 低频结构）
        #   - 通道变化的过渡块 → 保留 7×7 分组卷积（负责通道变换）
        if wt_levels > 0 and in_channels == out_channels:
            self.dwconv = WTConv2d(in_channels, kernel_size=wt_kernel_size, wt_levels=wt_levels)
        else:
            dw_groups = math.gcd(in_channels, out_channels)
            self.dwconv = nn.Conv2d(in_channels, out_channels, kernel_size=7, groups=dw_groups, padding=3)
        self.act = nn.GELU()
        self.norm = LayerNorm(out_channels, eps=1e-6, data_format='channels_first')

        if not self.linear:
            # 卷积版倒瓶颈：1×1 升维到 4 倍，再 1×1 还原
            self.pwconv1 = nn.Conv2d(out_channels, out_channels * 4, kernel_size=1)
            self.pwconv2 = nn.Conv2d(4 * out_channels, out_channels, kernel_size=1)
            self.grn = GlobalResponseNorm(4 * out_channels, channels_last=False)
        else:
            # 线性版（用于 channels_last 格式，本模型默认不走这条分支）
            self.pwconv1 = nn.Linear(out_channels, 4 * out_channels)
            self.pwconv2 = nn.Linear(4 * out_channels, out_channels)
            self.grn = GlobalResponseNorm(4 * out_channels, channels_last=True)

        self.drop_path = DropPath(drop_path)

        # shortcut：通道数一致时直接恒等；不一致时用 1×1 卷积对齐通道
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels,
                          out_channels,
                          kernel_size=1,
                          bias=False))

    def forward(self, x):
        # 残差分支（可能含 1×1 通道对齐）
        input = self.shortcut(x)

        # 空间建模 + 归一化
        x = self.dwconv(x)
        x = self.norm(x)

        if not self.linear:
            # 卷积版倒瓶颈：1×1 升维 -> GELU -> GRN -> 1×1 降维
            x = self.pwconv1(x)
            x = self.act(x)
            x = self.grn(x)
            x = self.pwconv2(x)
        else:
            # 线性版：先转 channels_last，再全部用 Linear 运算
            x = x.permute(0, 2, 3, 1)
            x = self.pwconv1(x)
            x = self.act(x)
            x = self.grn(x)
            x = self.pwconv2(x)
            x = x.permute(0, 3, 1, 2)

        # 残差连接 + 随机深度（训练时随机丢弃整个分支，推理时恒等）
        x = input + self.drop_path(x)
        return x


class SOConvNeXt(nn.Module):
    """单分支 ConvNeXt 骨干（光学和 SAR 各用一个独立实例）。

    结构：
        conv1(7×7 Conv + BN)
          └> stage1 ──┬─────────────────────┐
                      └> stage2(x2 + x0 拼接) ──┬──────────────┐
                                                 └> stage3(x3 + x1 拼接)
                                                    └> ASPP ─> 输出特征

    可调参数：
      depths         各 stage 的 Block 数，默认 [1,1,1,1]（总数 = sum(depths)）
      dims           各 stage 通道数，默认 [32,32,64,32]
                     注意 stage3 的输入通道 = dims[2] + dims[0]（因为拼接了 x0）
      num_features   最终输出通道数，默认 8
      in_chans       输入通道，默认 1（灰度图）
      drop_path_rate 随机深度概率（全部 Block 共享的线性递增率，默认 0 = 关闭）
    """

    def __init__(self,
                 depths=(2, 3, 2),
                 dims=(32, 32, 64, 32),
                 num_features=8,
                 in_chans=1,
                 drop_path_rate=0.1,
                 atrous_rates=(1, 2, 3),
                 aspp_mid_channels=8,
                 use_checkpoint=False,
                 wt_levels=(0, 3, 3),
                 wt_kernel_size=5):
        super().__init__()
        self.depths = list(depths)
        self.dims = list(dims)
        self.use_checkpoint = use_checkpoint
        # 各 stage 的小波分解级数（0 = 该 stage 不用 WTConv）
        #   stage1 浅层保细节用 2 级；stage2/3 深层扩大上下文用 3 级
        self.wt_levels = list(wt_levels)

        self.stages = nn.ModuleList()  # 预留容器（当前实现用下面的 stage1~3）
        # DropPath 概率在各 Block 间线性递增（浅层小、深层大）
        total_blocks = sum(self.depths[:3])
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, total_blocks)]
        cur = 0

        def _make_stage(in_ch, out_ch, depth, start_idx, levels):
            blocks = []
            for j in range(depth):
                c_in = in_ch if j == 0 else out_ch
                blocks.append(Block(in_channels=c_in, out_channels=out_ch,
                                    drop_path=dp_rates[start_idx + j],
                                    wt_levels=levels, wt_kernel_size=wt_kernel_size))
            return nn.Sequential(*blocks)

        self.stage1 = _make_stage(dims[0], dims[1], self.depths[0], cur, self.wt_levels[0])
        cur += self.depths[0]

        self.stage2 = _make_stage(dims[1], dims[2], self.depths[1], cur, self.wt_levels[1])
        cur += self.depths[1]

        # stage3 输入 = dims[2] + dims[0]（来自与 x0 的密集拼接）
        self.stage3 = _make_stage(dims[2] + dims[0], dims[3], self.depths[2], cur, self.wt_levels[2])
        cur += self.depths[2]

        # 输入投影：7×7 卷积 + BN（stride=1，保持 256/128 分辨率）
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=7, padding=3, stride=1, bias=False),
            nn.BatchNorm2d(dims[0]),
        )

        # ASPP：多尺度空洞卷积（1×1 + 空洞率 1/2/3 三个分支），输出 num_features 通道
        aspp_in_channels = dims[3] + dims[1]
        self.aspp = ASPP(
            aspp_in_channels,
            atrous_rates=atrous_rates,
            out_channels=num_features,
            mid_channels=aspp_mid_channels,
        )

    def _run_stage(self, stage, x):
        if self.use_checkpoint and self.training and x.requires_grad:
            for blk in stage:
                x = checkpoint(blk, x, use_reentrant=False)
            return x
        return stage(x)

    def forward_features(self, x):
        """提取 ASPP 之前的多级融合特征 x3 (B, dims[3]+dims[1], H, W)，供 FCMAE 解码重构使用。"""
        # x0: 输入投影后的特征 (B, dims[0], H, W)
        x0 = self.conv1(x)

        # stage1 -> x1
        x1 = self._run_stage(self.stage1, x0)
        # 密集连接 1：stage2 输出与 x0 拼接（通道数 = dims[2] + dims[0]）
        x2 = torch.cat([self._run_stage(self.stage2, x1), x0], 1)

        # 密集连接 2：stage3 输出与 x1 拼接（通道数 = dims[3] + dims[1]）
        x3 = torch.cat([self._run_stage(self.stage3, x2), x1], 1)
        return x3

    def forward(self, x):
        x3 = self.forward_features(x)
        # 多尺度融合，输出 num_features 通道的特征图
        output = self.aspp(x3)
        return output


class L2NormDense(nn.Module):
    """沿通道维做逐像素 L2 归一化。

    作用：让每个空间位置的描述子成为单位向量，使两分支特征尺度一致，
          便于后续 SSD/余弦相似度计算（与 fft_match_batch 的推导假设一致）。
    注意：归一化按「通道维」进行，所以特征通道数 num_features 会决定描述子维度。
    """

    def __init__(self):
        super(L2NormDense, self).__init__()
        self.eps = 1e-10   # 防止除零

    def forward(self, x):
        # 在 FP32 下做逐像素 L2 归一化，避免混合精度下开方/除零精度损失
        x = x.float()
        norm = torch.sqrt(torch.sum(x * x, dim=1) + self.eps)
        x = x / norm.unsqueeze(1).expand_as(x)

        return x


class RMSO_ConvNeXt(nn.Module):
    """RMSO-ConvNeXt 顶层模型：双分支特征提取 + L2 归一化。

    分支说明：
      ResNet_Opt : 光学参考图分支
      ResNet_Sar : SAR 模板分支（干净 SAR 与加噪 SAR/RM 共用这一分支）

    可调参数：
      num_features：输出特征通道数（默认 8）。会同时作用于两个分支和 L2 归一化，
                    也是 SSD 计算的描述子维度；改小省显存，改大表达更强。

    forward 输入约定：
      input_opt      (B, 1, 256, 256)  光学参考图
      input_sar      (B, 1, 128, 128)  干净 SAR 模板
      input_sar_mask (B, 1, 128, 128)  可选：加噪 SAR（RM）

    注意：第三个输入参数名虽然叫 sar_mask，在本项目训练/测试中实际传入的是
          「加噪后的 SAR(RM)」，不是掩膜。名字沿用自原实现。
    """

    def __init__(self,
                 num_features=8,
                 depths=(2, 3, 2),
                 dims=(32, 32, 64, 32),
                 drop_path_rate=0.1,
                 atrous_rates=(1, 2, 3),
                 aspp_mid_channels=8,
                 use_checkpoint=False,
                 wt_levels=(0, 3, 3),
                 wt_kernel_size=5):
        super(RMSO_ConvNeXt, self).__init__()
        # 两个结构相同、参数独立的分支（非权重共享）
        self.ResNet_Opt = SOConvNeXt(
            depths=depths,
            dims=dims,
            num_features=num_features,
            drop_path_rate=drop_path_rate,
            atrous_rates=atrous_rates,
            aspp_mid_channels=aspp_mid_channels,
            use_checkpoint=use_checkpoint,
            wt_levels=wt_levels,
            wt_kernel_size=wt_kernel_size,
        )
        self.ResNet_Sar = SOConvNeXt(
            depths=depths,
            dims=dims,
            num_features=num_features,
            drop_path_rate=drop_path_rate,
            atrous_rates=atrous_rates,
            aspp_mid_channels=aspp_mid_channels,
            use_checkpoint=use_checkpoint,
            wt_levels=wt_levels,
            wt_kernel_size=wt_kernel_size,
        )

    def input_norm(self, x):
        """逐样本输入标准化：(x - mean) / std。

        - 按每个样本的全部像素统计均值/标准差（不是按通道）
        - 对 mean/std 做 detach：它们是统计量，不作为可学习梯度路径
        - 作用：消除光学/SAR 两模态整体亮度与对比度差异
        """
        flat = x.contiguous().view(x.size(0), -1)
        mp = torch.mean(flat, dim=1)          # 每样本均值
        sp = torch.std(flat, dim=1) + 1e-7    # 每样本标准差（加 eps 防除零）
        return (
                x -
                mp.detach().unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand_as(x)
        ) / sp.detach().unsqueeze(-1).unsqueeze(-1).unsqueeze(1).expand_as(x)

    def forward(self, input_opt, input_sar, input_sar_mask=None):
        # 1) 两模态分别做输入标准化
        input_opt = self.input_norm(input_opt)
        input_sar = self.input_norm(input_sar)

        # 2) 双分支特征提取
        features_opt = self.ResNet_Opt(input_opt)
        features_sar = self.ResNet_Sar(input_sar)

        if input_sar_mask is None:
            # 两输入：返回光学特征 + 干净 SAR 特征
            return L2NormDense()(features_opt), L2NormDense()(features_sar)
        else:
            # 三输入：额外处理 RM（加噪 SAR），复用同一个 SAR 分支
            input_sar_mask = self.input_norm(input_sar_mask)
            features_sar_mask = self.ResNet_Sar(input_sar_mask)
            return (L2NormDense()(features_opt),
                    L2NormDense()(features_sar),
                    L2NormDense()(features_sar_mask))


class ASPPConv(nn.Sequential):
    """ASPP 的一个空洞卷积分支：深度可分离空洞卷积 + 1×1 投影 + BN + GELU。

    参数：
      dilation：空洞率，越大感受野越大（不同分支用不同 rate 覆盖多尺度）
    注意：groups=in_channels 表示深度可分离，显存开销小。
    """
    def __init__(self, in_channels, out_channels, dilation):
        modules = [
            # 深度可分离空洞卷积（padding=dilation 保持分辨率）
            nn.Conv2d(in_channels, in_channels, 3, padding=dilation,
                      dilation=dilation, groups=in_channels, bias=False),
            # 1×1 卷积做通道投影
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        ]
        super(ASPPConv, self).__init__(*modules)


class ASPPPooling(nn.Sequential):
    """ASPP 的全局池化分支（自适应均值池化 -> 1×1 -> BN -> GELU，再上采样回原尺寸）。

    注意：当前 ASPP.forward 未调用此分支（仅定义）。如需引入全局上下文可启用。
    """
    def __init__(self, in_channels, out_channels):
        super(ASPPPooling, self).__init__(
            nn.AdaptiveAvgPool2d(1),  # 池化到 1×1，获取全局信息
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU())

    def forward(self, x):
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        # 双线性插值恢复到原分辨率
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class ASPP(nn.Module):
    """空洞空间金字塔池化：多尺度特征融合。

    组成：
      1 个 1×1 卷积分支 + 每个空洞率一个 ASPPConv 分支
      最后 concat 所有分支，再用 1×1 投影回 out_channels

    可调参数：
      atrous_rates : 空洞率列表，默认 [1,2,3]；增加/增大可扩大感受野
      out_channels : 输出通道数，默认 8（与 num_features 对应）
    注意：修改 atrous_rates 的数量会改变投影层输入通道，需重新初始化训练。
    """
    def __init__(self, in_channels, atrous_rates, out_channels=8, mid_channels=None):
        super(ASPP, self).__init__()
        branch_ch = out_channels if mid_channels is None else mid_channels
        modules = []

        # 分支 1：1×1 卷积（不改变感受野，提供点式特征）
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.GELU()))

        # 分支 2..N：不同空洞率的深度可分离卷积
        rates = tuple(atrous_rates)
        for rate in rates:
            modules.append(ASPPConv(in_channels, branch_ch, rate))

        self.convs = nn.ModuleList(modules)

        # 融合投影：concat 后 1×1 卷积降回 out_channels
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * branch_ch, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)   # 通道维拼接
        return self.project(res)      # 1×1 融合
