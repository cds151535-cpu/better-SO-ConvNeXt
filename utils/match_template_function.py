# 论文附带的「FFT 加速 SSD 模板匹配」实现
#
# 用途：给定参考图特征 feature_ref 和模板特征 feature_t，输出所有候选位置的
#       平方差（SSD）相关图；SSD 最小值处即最佳匹配位置。
#
# 用 FFT 的原因：空域滑动窗口计算 SSD 是 O(N*M)，这里借卷积定理把相关运算
#   转为频域逐点相乘，复杂度降到 O(N log N)。
#
# 输入/输出形状：
#   feature_ref : (B, C, H_ref, W_ref)  参考图（光学）特征
#   feature_t   : (B, C, H_tpl, W_tpl)  模板（SAR）特征
#   返回        : (B, H_ref-H_tpl+1, W_ref-W_tpl+1)
#                 索引方式 [y, x]（第 1 维是高=y，第 2 维是宽=x），与 demo.py 一致
#
# 注意：
#   - 这里只计算了 SSD 的「参考能量项 - 2×互相关项」，省略了模板能量项（常数，
#     不影响 argmin），所以数值上不是严格的 SSD，但排序等价。
#   - search_rad=0 时在整幅参考图上搜索；非 0 时只搜索中心 2*search_rad 区域。
import numpy as np
import torch


def fft_match_batch(feature_ref, feature_t, search_rad=0):
    """FFT 加速批量 SSD 匹配。

    参数：
      feature_ref : 参考图特征 (B, C, H_ref, W_ref)
      feature_t   : 模板特征   (B, C, H_tpl, W_tpl)
      search_rad  : 搜索半径。0 = 全图搜索；
                    >0 = 只在参考图中心 ±search_rad 的窗口内搜索
    返回：
      (B, H, W) 的 SSD 相关图；H = H_ref-H_tpl+1，W = W_ref-W_tpl+1（全图搜索时）
    """
    search_rad = int(search_rad)

    # 注意变量命名沿用了原实现：w/h 实际对应 feature_ref 的 W/H（宽/高）
    b, c, w, h = np.shape(feature_ref)
    if search_rad == 0:
        # 全图搜索：候选位置数 = 参考尺寸 - 模板尺寸 + 1
        B, C, W, H = np.shape(feature_t)
        temp1 = w - W     # 竖直方向候选数 - 1
        temp2 = h - H     # 水平方向候选数 - 1
    else:
        # 局部搜索：两个方向各 2*search_rad 个候选
        temp1 = 2 * search_rad
        temp2 = 2 * search_rad

    # ---- 第一部分：参考图特征平方的能量项 ----
    # T 是"有效区域"指示图（只在前 (h-temp1)×(w-temp2) 区域为 1），
    # 用它与平方特征做相关，得到每个候选窗口内参考能量的和。
    T = torch.zeros_like(feature_ref)
    T[:, :, 0:h - temp1, 0:w - temp2] = 1

    sen_x = feature_ref ** 2              # 逐元素平方
    tmp1 = torch.fft.fft2(sen_x)          # FFT
    tmp2 = torch.fft.fft2(T)
    # 频域共轭相乘 = 空域相关
    tmp_sum = torch.sum(tmp1 * torch.conj(tmp2), 1)

    ssd_f_1 = torch.fft.ifft2(tmp_sum)    # 逆变换回空域
    ssd_fr_1 = ssd_f_1.real               # 取实部（虚部是数值误差）
    ssd_fr_1 = ssd_fr_1[:, 0:temp1 + 1, 0:temp2 + 1]   # 裁到候选区域

    # ---- 第二部分：参考图与模板的互相关项 ----
    if search_rad != 0:
        # 局部搜索：从模板中截取中心区域
        ref_T = feature_t[:, :, search_rad:w - search_rad,
                search_rad:h - search_rad]
    else:
        ref_T = feature_t

    # 把模板放到与参考图同尺寸的画布左上角，便于 FFT 相乘
    ref_Tx = torch.zeros_like(feature_ref)
    ref_Tx[:, :, 0:w - temp1, 0:h - temp2] = ref_T

    tmp1 = torch.fft.fft2(feature_ref)
    tmp2 = torch.fft.fft2(ref_Tx)
    tmp_sum = torch.sum(tmp1 * torch.conj(tmp2), 1)

    ssd_f_2 = torch.fft.ifft2(tmp_sum)
    ssd_fr_2 = ssd_f_2.real
    ssd_fr_2 = ssd_fr_2[:, 0:temp1 + 1, 0:temp2 + 1]

    # ---- 组合：SSD ≈ 参考能量 - 2×互相关（模板能量项省略） ----
    # 除以 w*h 做窗口尺寸归一化，使不同尺度下的数值可比。
    ssd_batch = (ssd_fr_1 - 2 * ssd_fr_2) / w / h

    return ssd_batch


