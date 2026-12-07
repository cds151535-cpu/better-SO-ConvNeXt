# =============================================================================
# train.py —— 训练脚本（主流程）
#
# 代码分块（按文件顺序）：
#   1. 配置常量        DATA_ROOT / 训练验证划分文件 / 尺寸 / 特征通道数
#   2. load_pairs      读取 data_split 下 txt，两行为一对（光学、SAR）
#   3. GF3MatchDataset 随机裁剪 SAR 模板 + 记录真值 (x,y)（无人工噪声）
#   4. init_weights    模型 Kaiming 初始化
#   5. model_forward   一次前向得到光学/SAR 两分支特征 + 一张 SSD
#   6. compute_accuracy 按 L2 距离阈值判定匹配是否正确
#   7. 损失函数        score = 1 - SSD / build_pos_neg_mask /
#                      adaptive_sample_weight_loss（仅干净光学–SAR）
#   8. 训练循环        train_one_epoch / save_checkpoint / plot / run_small_test / main
#
# ============================ 调参速查 ============================
# 【数据】DATA_ROOT、TRAIN_SPLIT_FILES、VAL_SPLIT_FILES、CROP_SIZE
# 【模型】NUM_FEATURES（特征通道），结构参数在 model/RMSO_ConvNeXt.py
# 【损失】adaptive_sample_weight_loss 的 yp/yn/margin_pos/margin_neg/gamma（命令行 --gamma）
# 【训练】命令行 --epochs(默认 120) --save-every(默认 1) --batch-size(默认 8) --weight-decay
# 【评估】ACC_THRESHOLDS = (1, 3, 6, 10) 像素，训练集与验证集都按这 4 个阈值统计
# 说明：本文件是基础 SO（光学–SAR）训练，训练/验证都不添加人工噪声，
#       只计算一张光学–SAR SSD 图并只使用干净样本的自适应加权匹配损失。
#       train_revision.py 是本实验的独立入口。
# =============================================================================

import argparse
import json
import os
import random
import time

# 必须在 import torch / 任何 CUDA 调用之前设置：
# 让 CUDA 设备序号按 PCI 总线顺序排列，与 nvidia-smi 的默认编号一致。
# 否则 CUDA 的 cuda:1 在多卡机器上可能对应 nvidia-smi 的 GPU0。
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# 中文字体配置，避免图中中文显示为方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from model import RMSO_ConvNeXt
from utils import fft_match_batch
from utils.resource_monitor import (
    ResourceMonitor, collect_system_info, format_system_info,
    format_summary, save_report,
)


# ============================ 配置 ============================
# 数据集目录：默认项目下的 3MOS_Data/，训练可用 --data-root 指向外部目录。
# 用 __file__ 定位，因此从任意工作目录启动都能找到数据。
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(PROJECT_ROOT, "3MOS_Data")
SPLIT_DIR = os.path.join(DATA_ROOT, "data_split")

# 4 个场景的 train 划分文件（用户选择：用 train 划分构建训练集）
TRAIN_SPLIT_FILES = [
    "GF3_plain_train.txt",
    "GF3_rural_train.txt",
    "GF3_urban_train.txt",
    "GF3_water_train.txt",
]

# val 划分（训练结束后小测试用，不出现在训练集中）
VAL_SPLIT_FILES = [
    "GF3_plain_val.txt",
    "GF3_rural_val.txt",
    "GF3_urban_val.txt",
    "GF3_water_val.txt",
]

OPT_SIZE = 256    # 光学参考图尺寸（全图，不裁剪）
SAR_SIZE = 256    # SAR 原图尺寸
CROP_SIZE = 128   # SAR 随机裁剪子图尺寸（模板）

NUM_FEATURES = 8  # 网络输出的特征通道数

# 匹配正确率的判定阈值（像素，L2 距离 <= 阈值算命中）。
# 训练集与验证集都按这组阈值统计；要增删阈值改这里即可。
ACC_THRESHOLDS = (1, 3, 6, 10)

# 实验标识：写入每个 checkpoint，续训时用于区分 SO 与旧的 RMSO/噪声实验。
# 旧 RMSO 断点没有 mode 字段，因此会被 load_checkpoint_for_so() 拒绝。
SO_MODE = "SO_2x_WT_FCMAE"
SO_EXPERIMENT = "SO_2x_WT_FCMAE_3MOS_GF3_256_128_clean_osmnet_loss_v1"


def so_experiment_name(sat="GF3", use_wt=True):
    """按卫星与是否启用 WTConv 返回实验标识（防止混用不同结构断点）。"""
    tag = "SO_2x_WT_FCMAE" if use_wt else "SO_2x_FCMAE"
    return f"{tag}_3MOS_{sat}_256_128_clean_osmnet_loss_v1"


def split_files_for_sat(split_dir, sat="GF3", split="train"):
    """自动发现 data_split 下 <sat>_<scene>_<split>.txt 划分文件列表。"""
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"找不到划分目录: {split_dir}")
    prefix, suffix = f"{sat}_", f"_{split}.txt"
    names = sorted(n for n in os.listdir(split_dir)
                   if n.startswith(prefix) and n.endswith(suffix))
    if not names:
        raise FileNotFoundError(f"{sat} 在 {split_dir} 下没有任何 {split} 划分文件")
    return names

# 沿用实验 B 的绝对轮次计划；先恢复优化器，再按下一轮覆盖 lr。
LR_SCHEDULE = [
    {"end_epoch": 60, "lr": 1e-3},
    {"end_epoch": 80, "lr": 3e-4},
    {"end_epoch": 100, "lr": 1e-4},
    {"end_epoch": 120, "lr": 3e-5},
]


def set_epoch_lr(optimizer, epoch_num):
    """设置从 1 开始的绝对轮次对应学习率，保留优化器动量等状态。"""
    if not 1 <= epoch_num <= LR_SCHEDULE[-1]["end_epoch"]:
        raise ValueError("当前学习率计划仅覆盖第 1–120 轮")
    lr = next(stage["lr"] for stage in LR_SCHEDULE if epoch_num <= stage["end_epoch"])
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def loss_config(gamma=32.0):
    """Record the transplanted OSMNet loss, not an unpublished SO author setup."""
    return {
        "version": "osmnet_author_loss_v1",
        "similarity": "1 - original_reduced_ssd",
        "yp": 1.25, "yn": -0.25,
        "margin_pos": 0.75, "margin_neg": 0.25,
        "gamma": float(gamma), "positive_radius": 1,
        "detach_weights": True,
    }


def resolve_device(spec="cuda"):
    """把命令行设备写法规整成 torch.device。

    支持：
      "cuda" / "auto" -> 有 CUDA 用 cuda，否则 cpu
      "2"             -> cuda:2（多卡机器选第 3 张卡）
      "cuda:2"        -> 原样使用
      "cpu"           -> cpu
    """
    spec = str(spec).strip().lower()
    if spec in ("", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec.isdigit():
        spec = "cuda:" + spec
    device = torch.device(spec)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("指定了 CUDA 设备，但当前环境 torch.cuda.is_available()=False")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(
                f"device={spec} 超出可见 GPU 数量 {torch.cuda.device_count()}。"
                "若设置了 CUDA_VISIBLE_DEVICES，请用可见范围内的逻辑序号。"
            )
    return device


def describe_device(device):
    """返回便于确认的 device 描述：cuda:1 (NVIDIA GeForce RTX 4090, 47.99 GB)。"""
    if device.type != "cuda":
        return str(device)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    return f"{device} ({props.name}, {props.total_memory / 1024 ** 3:.2f} GB)"


# ============================ 配对列表读取 ============================
def load_pairs(split_files, split_dir=SPLIT_DIR):
    """读取划分文件，返回配对列表 [(opt_path, sar_path), ...]。

    文件格式：每两行为一对，上一行光学图相对路径，下一行 SAR 图相对路径。
    """
    pairs = []
    for fn in split_files:
        path = os.path.join(split_dir, fn)
        with open(path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        assert len(lines) % 2 == 0, f"{fn} 行数不是偶数：{len(lines)}"
        for i in range(0, len(lines), 2):
            opt_rel, sar_rel = lines[i], lines[i + 1]
            pairs.append((opt_rel, sar_rel))
    return pairs


# ============================ 数据集 ============================
class GF3MatchDataset(Dataset):
    """SAR-光学图像匹配训练集（无人工噪声的 SO 版本）。

    每个样本返回三元组 (opt, sar, gt)：
        opt : (1, 256, 256) 灰度图，光学参考图（全图）
        sar : (1, 128, 128) 灰度图，从 256x256 SAR 图随机裁剪出的子图（原始 SAR 模板）
        gt  : (2,) float32，裁剪左上角坐标 (x, y)，即模板在参考图中的真实位置

    采样模式：train=True 时裁剪每轮随机重采样（训练用）；
              train=False 时按 idx 固定裁剪（验证用，可复现）。

    真值说明：
        gt = [crop_x, crop_y]，是模板在 256x256 光学参考图上的左上角像素坐标
        （x 为水平/宽方向，y 为垂直/高方向，与 PIL crop 的 (left, top) 一致）。
        fft_match_batch 输出的 SSD 图按 [y, x] 索引（第1维=高=y，第2维=宽=x），
        与 demo.py 的 y=index[0]、x=index[1] 一致，后续损失直接用它定位。
    """

    def __init__(self, pairs, data_root=DATA_ROOT, crop_size=CROP_SIZE,
                 seed=None, transform=None, train=True):
        self.pairs = pairs
        self.data_root = data_root
        self.crop_size = crop_size
        self.seed = seed
        self.train = train
        # 随机源用全局 random / np.random：
        #   num_workers=0 时由 main() 播种；
        #   num_workers>0 时由 DataLoader 的 worker_init_fn 每个 worker 独立播种。
        # 默认转成 [0,1] 的 float 张量，通道维在前
        self.transform = transform if transform is not None else T.ToTensor()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        opt_rel, sar_rel = self.pairs[idx]
        opt_path = os.path.join(self.data_root, opt_rel.replace("\\", os.sep))
        sar_path = os.path.join(self.data_root, sar_rel.replace("\\", os.sep))

        # 光学参考图：转为灰度单通道，保持全图 256x256
        opt_img = Image.open(opt_path).convert("L")

        # SAR 图：转灰度后随机裁剪 128x128 子图，并记录裁剪左上角作为真值
        sar_img = Image.open(sar_path).convert("L")
        w, h = sar_img.size
        if w < self.crop_size or h < self.crop_size:
            raise ValueError(f"图像尺寸 {sar_img.size} 小于裁剪尺寸 {self.crop_size}: {sar_path}")

        max_x = w - self.crop_size
        max_y = h - self.crop_size
        if self.train:
            # 训练：用全局随机源，随 epoch 变化（num_workers=0 由 main 播种，>0 由 worker_init_fn）
            crop_x = random.randint(0, max_x)
            crop_y = random.randint(0, max_y)
        else:
            # 验证/评估：固定裁剪（同一 idx 每轮一致，保证可复现）
            base = 0 if self.seed is None else self.seed
            r = random.Random(base * 100000 + idx)
            crop_x = r.randint(0, max_x)
            crop_y = r.randint(0, max_y)

        # PIL crop 框为 (left, top, right, bottom)
        sar_crop = sar_img.crop(
            (crop_x, crop_y, crop_x + self.crop_size, crop_y + self.crop_size)
        )

        opt = self.transform(opt_img)          # (1, 256, 256)
        sar = self.transform(sar_crop)         # (1, 128, 128)
        gt = torch.tensor([crop_x, crop_y], dtype=torch.float32)

        return opt, sar, gt


# ============================ 模型初始化 ============================
def load_fcmae_pretrain(model, ckpt_path, device):
    """加载 FCMAE 自监督预训练导出的 RMSO_ConvNeXt 骨干权重（供下游匹配微调）。"""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ck.get("model_state_dict", ck.get("backbone_state_dict", ck))
    # 兼容直接保存完整 DualFCMAE 的情况：自动剥离 backbone. 前缀
    if any(k.startswith("backbone.") for k in state.keys()):
        state = {k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")}
    # 过滤掉解码器或维度不匹配的键，仅加载匹配的骨干参数
    model_sd = model.state_dict()
    filtered = {k: v for k, v in state.items() if k in model_sd and model_sd[k].shape == v.shape}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(f"FCMAE Pretrain loaded: {ckpt_path} (matched={len(filtered)}/{len(model_sd)}, "
          f"missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    return ck


def init_weights(m):
    """Kaiming 正态初始化卷积层与全连接层（其余层保持各自默认初始化）。"""
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


# ============================ 前向 ============================
def model_forward(model, opt, sar):
    """一次双输入前向，返回特征与一张光学–原始 SAR 的 SSD 相关图。

    返回 (opt_feat, sar_feat, ssd_sar_opt)：
        opt_feat    : 光学特征 (B, 8, 256, 256)
        sar_feat    : 原始 SAR 特征 (B, 8, 128, 128)
        ssd_sar_opt : SAR↔Optical 的 SSD (B, 129, 129)，按 [y, x] 索引
    """
    use_amp = opt.is_cuda and torch.cuda.is_bf16_supported()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        opt_feat, sar_feat = model(opt, sar)      # 主干 BF16 加速，L2Norm 内部已回 FP32
    ssd_sar_opt = fft_match_batch(opt_feat.float(), sar_feat.float())
    return opt_feat, sar_feat, ssd_sar_opt


def compute_distances(ssd, gt):
    """计算每个样本「预测位置」与「真值位置」的 L2 像素距离。

    ssd: (B, h, w) SSD 相关图，按 [y, x] 索引
    gt : (B, 2) 真值左上角 [x, y]
    返回 (B,) float 距离。

    说明：SSD 最小处 = 最匹配位置。先算一次距离，再对多个阈值做比较，
          避免每个阈值都重复做一次 argmin。
    """
    B, _, w = ssd.shape
    flat_idx = ssd.view(B, -1).argmin(dim=1)   # 最小 SSD = 最匹配
    y_pred = flat_idx // w                     # 第 1 维 = 高 = y
    x_pred = flat_idx % w                      # 第 2 维 = 宽 = x
    dx = x_pred - gt[:, 0]
    dy = y_pred - gt[:, 1]
    return torch.sqrt(dx * dx + dy * dy)


def compute_accuracy(ssd, gt, thresh=1):
    """在给定阈值下的匹配正确率掩码。

    ssd: (B, h, w) SSD 相关图，按 [y, x] 索引
    gt : (B, 2) 真值左上角 [x, y]
    返回 (B,) bool：预测位置与 gt 的 L2 距离 <= thresh 时为 True。
    """
    return compute_distances(ssd, gt) <= thresh


# ============================ 损失函数 ============================
def build_pos_neg_mask(gt, h, w, neigh_r=1):
    """根据真值构造正样本掩码。

    gt: (B, 2) 的 [x, y] 左上角像素坐标
    h, w: SSD 图尺寸（高、宽，这里均为 129）
    neigh_r: 邻域半径，正样本 = GT 及其 (2*neigh_r+1)^2 方形邻域；其余为负样本。

    返回 pos_mask (B, h, w) bool。SSD 图按 [y, x] 索引（dim1=高=y，dim2=宽=x）。
    """
    B = gt.shape[0]
    gt = gt.long()
    xs = gt[:, 0].view(B, 1, 1)  # x = 宽方向
    ys = gt[:, 1].view(B, 1, 1)  # y = 高方向

    yy = torch.arange(h, device=gt.device).view(1, h, 1)  # dim1 = y
    xx = torch.arange(w, device=gt.device).view(1, 1, w)  # dim2 = x

    pos_mask = (torch.abs(xx - xs) <= neigh_r) & (torch.abs(yy - ys) <= neigh_r)
    return pos_mask


def adaptive_sample_weight_loss(ssd, gt, neigh_r=1,
                                yp=1.25, yn=-0.25,
                                margin_pos=0.75, margin_neg=0.25,
                                gamma=32.0):
    """OSMNet 作者公开实现的匹配损失，迁移到当前 SO 的候选图。

    来源: zhanghan9718/OSMNet, OSMNet_train_test.py,
          fft_match_batch / loss_fft_match_batch.
    ssd 必须是现有 FFT 返回的 (参考能量 - 2*互相关)/参考图面积，
    不补模板能量，不转平均余弦，不做分数图 z-score/sigmoid/clamp。
    默认参数对应 margin=0.25、gamma=32。正样本为 GT 的 3x3 邻域；
    边界处裁剪邻域，用 mask 支持一个 batch 内不同的正样本数量。
    这沿用了 OSMNet 的损失定义，并不证明是 SO 作者未公开的训练配置。
    """
    score = 1.0 - ssd
    mask = build_pos_neg_mask(gt, *score.shape[-2:], neigh_r)

    ap = torch.relu(yp - score).detach()
    an = torch.relu(score - yn).detach()
    lp = (-gamma * ap * (score - margin_pos)).masked_fill(~mask, -torch.inf)
    ln = (gamma * an * (score - margin_neg)).masked_fill(mask, -torch.inf)
    return F.softplus(torch.logsumexp(lp.flatten(1), 1) +
                      torch.logsumexp(ln.flatten(1), 1)).mean()


# ============================ 训练 ============================
def train_one_epoch(model, loader, optimizer, device, gamma=32.0,
                    max_steps=None, log_every=100):
    """训练一个 epoch（只用干净光学–原始 SAR 的匹配损失）。

    损失：adaptive_sample_weight_loss(ssd_sar_opt, gt, gamma=gamma)
    返回：{"total": 平均损失, "acc": {阈值: 训练集正确率}}。
    """
    model.train()
    accum = {"total": 0.0, "correct": {t: 0 for t in ACC_THRESHOLDS}}
    n = 0
    total_steps = len(loader)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)

    for step, (opt, sar, gt) in enumerate(loader):
        opt = opt.to(device, non_blocking=True)
        sar = sar.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)

        _, _, ssd_sar_opt = model_forward(model, opt, sar)

        # 只算一次距离，再对 ACC_THRESHOLDS 逐个阈值比较
        dist = compute_distances(ssd_sar_opt, gt)

        # 只保留光学–原始 SAR 的自适应样本加权匹配损失
        loss = adaptive_sample_weight_loss(ssd_sar_opt, gt, gamma=gamma)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        b = opt.size(0)
        accum["total"] += loss.item() * b
        for t in ACC_THRESHOLDS:
            accum["correct"][t] += (dist <= t).sum().item()
        n += b

        if log_every > 0 and (step + 1) % log_every == 0:
            pct = 100.0 * (step + 1) / total_steps
            acc_str = _format_acc({t: accum["correct"][t] / n for t in ACC_THRESHOLDS})
            print(f"  step {step + 1}/{total_steps} ({pct:5.1f}%)  "
                  f"loss={loss.item():.4f}  avg={accum['total'] / n:.4f}  "
                  f"{acc_str}", flush=True)

        if max_steps is not None and step + 1 >= max_steps:
            break

    return {
        "total": accum["total"] / n,
        "acc": {str(t): accum["correct"][t] / n for t in ACC_THRESHOLDS},
    }


def _format_acc(acc):
    """把 {阈值: 正确率} 格式化成 "acc@1/3/6/10=0.12/0.55/..." 便于打印。

    兼容两种键类型：字符串（"1"）或整数（1）。
    """
    keys = [str(t) for t in ACC_THRESHOLDS]
    vals = "/".join(f"{(acc[k] if k in acc else acc[int(k)]):.4f}" for k in keys)
    return f"acc@{'/'.join(keys)}px={vals}"


def save_checkpoint(model, optimizer, epoch, metrics, acc_history, save_dir,
                    val_history=None, total_seconds=None, history=None,
                    extra_meta=None):
    """保存一轮权重（模型 + 优化器 + 指标历史），便于续训与事后分析。

    参数：
      metrics       : 本轮训练指标（含各阈值正确率）
      acc_history   : 训练集正确率历史 {阈值: [每轮值]}
      val_history   : 验证集历史（可选）
      total_seconds : 截至目前累计训练时长（秒，可选）
      extra_meta    : 额外写入 checkpoint 的元信息（如 mode/experiment），
                      续训时用于校验实验类型
    """
    path = os.path.join(save_dir, f"epoch_{epoch}.pth")
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "acc_history": acc_history,
        "val_history": val_history,
        "total_seconds": total_seconds,
        "history": history,
    }
    if extra_meta:
        payload.update(extra_meta)
    torch.save(payload, path)
    print(f"已保存 checkpoint: {path}")


def load_checkpoint_for_so(path, device, gamma=32.0, sat="GF3"):
    """续训只接受同一卫星/256-128/SO/OSMNet 损失配置的断点。

    路径不受限制；旧损失或其他数据集的断点需另做迁移实验，不能当作本实验续训。
    测试加载不调用此函数，旧权重仍可用于推理。
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    expected_exp = so_experiment_name(sat)
    if (ck.get("mode") != SO_MODE or ck.get("experiment") != expected_exp
            or ck.get("loss_config") != loss_config(gamma)):
        raise ValueError(
            f"{path} 与当前 {sat} SO 实验/损失配置不一致。"
            "首次使用新版损失请省略 --resume，从头训练；"
            "后续续训请使用本版本保存的断点，并保持 sat 与 gamma 一致。"
        )
    return ck


def new_acc_history():
    """创建空的训练集正确率历史：{阈值字符串: [每轮正确率]}。"""
    return {str(t): [] for t in ACC_THRESHOLDS}


def plot_accuracy_history(acc_history, save_path, title="训练集正确率随 epoch 变化"):
    """绘制训练集各阈值正确率随 epoch 变化曲线并保存。

    acc_history: {str(阈值): [每轮正确率, ...]}（也兼容旧格式的 list，按 @1px 画）。
    """
    # 兼容旧 checkpoint 里 acc_history 是 list（只有 @1px）的情况
    if isinstance(acc_history, list):
        acc_history = {"1": acc_history}

    plt.figure(figsize=(9, 6))
    for t in ACC_THRESHOLDS:
        ys = acc_history.get(str(t), [])
        if ys:
            plt.plot(range(1, len(ys) + 1), ys, marker="o", markersize=3,
                     label=f"@{t}px")
    plt.xlabel("epoch")
    plt.ylabel("准确率")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_validation_history(val_history, save_path):
    """绘制验证集正确率随 epoch 变化曲线（只有干净光学–SAR 一条曲线）。

    val_history: [{'epoch': e, 'n': N, 'acc': {阈值: 正确率}}, ...]
    """
    if not val_history:
        return
    epochs = [row["epoch"] for row in val_history]

    fig, ax = plt.subplots(figsize=(8, 5))
    for t in ACC_THRESHOLDS:
        ys = [row["acc"].get(str(t), float("nan")) for row in val_history]
        ax.plot(epochs, ys, marker="o", markersize=3, label=f"@{t}px")
    ax.set_xlabel("epoch")
    ax.set_ylabel("准确率")
    ax.set_title("验证集：干净光学–SAR")
    ax.legend()
    ax.grid(True)
    ax.set_ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


@torch.no_grad()
def validate(model, loader, device, max_steps=None):
    """在验证集上评估干净光学–原始 SAR 匹配在 ACC_THRESHOLDS 下的正确率。

    返回：
      {'n': 样本数, 'acc': {str(阈值): 正确率}}

    要点：
      - 不参与梯度/参数更新（@torch.no_grad + model.eval）
      - 保存并恢复 random / numpy / torch / cuda 的随机状态，
        避免验证过程改变训练下一轮的数据增强序列
      - 结束后恢复原来的 model.training 状态
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    was_training = model.training

    try:
        model.eval()
        counts = {str(t): 0 for t in ACC_THRESHOLDS}
        total = 0

        for step, (opt, sar, gt) in enumerate(loader):
            opt, sar, gt = [x.to(device, non_blocking=True) for x in (opt, sar, gt)]
            _, _, ssd = model_forward(model, opt, sar)

            dist = compute_distances(ssd, gt)
            for t in ACC_THRESHOLDS:
                counts[str(t)] += int((dist <= t).sum())
            total += len(gt)

            # 调试用：只验证前 N 个 batch（None = 全量）
            if max_steps is not None and step + 1 >= max_steps:
                break

        if not total:
            raise ValueError("Empty validation set")

        return {"n": total, "acc": {t: n / total for t, n in counts.items()}}
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        model.train(was_training)


def format_duration(seconds):
    """把秒数格式化为 "Xh Ym Zs" / "Ym Zs" / "Zs"。"""
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def run_small_test(model, device, n_samples=200, seed=123, save_path="test_result.png",
                   data_root=DATA_ROOT, sat="GF3", batch_size=6):
    """训练结束后的小测试：在 val 划分上测各阈值正确率，并可视化几个样本。

    红框 = 真值位置，绿框 = 预测位置（SSD argmin）。
    """
    model.eval()
    split_dir = os.path.join(data_root, "data_split")
    val_files = split_files_for_sat(split_dir, sat, "val")
    val_pairs = load_pairs(val_files, split_dir=split_dir)
    ds = GF3MatchDataset(val_pairs, data_root=data_root, seed=seed, train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

    correct = {t: 0 for t in ACC_THRESHOLDS}
    total = 0
    examples = []
    with torch.no_grad():
        for opt, sar, gt in loader:
            opt = opt.to(device)
            sar = sar.to(device)
            gt = gt.to(device)
            _, _, ssd_sar_opt = model_forward(model, opt, sar)

            dist = compute_distances(ssd_sar_opt, gt)
            for t in ACC_THRESHOLDS:
                correct[t] += (dist <= t).sum().item()

            if len(examples) < 4:
                w = ssd_sar_opt.size(2)
                flat_idx = ssd_sar_opt.view(ssd_sar_opt.size(0), -1).argmin(dim=1)
                y_pred = flat_idx // w
                x_pred = flat_idx % w
                for i in range(opt.size(0)):
                    if len(examples) >= 4:
                        break
                    examples.append((
                        opt[i, 0].cpu().numpy(),
                        (int(gt[i, 0].item()), int(gt[i, 1].item())),
                        (int(x_pred[i].item()), int(y_pred[i].item())),
                    ))
            total += opt.size(0)
            if total >= n_samples:
                break

    acc = {str(t): correct[t] / total for t in ACC_THRESHOLDS}
    print(f"小测试（val 划分，{total} 样本） {_format_acc(acc)}")

    _, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, (img, gt_xy, pred_xy) in zip(axes, examples):
        ax.imshow(img, cmap="gray")
        ax.add_patch(Rectangle(gt_xy, CROP_SIZE, CROP_SIZE, fill=False, edgecolor="r", lw=2))
        ax.add_patch(Rectangle(pred_xy, CROP_SIZE, CROP_SIZE, fill=False, edgecolor="g", lw=2))
        ax.set_title("red=GT  green=pred")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"测试可视化已保存: {save_path}")
    return acc


def parse_args():
    """命令行参数（也是主要调参入口）。默认值即当前实验配置。"""
    parser = argparse.ArgumentParser(description="SO-ConvNeXt GF3 训练（OSMNet 损失，120 轮分段学习率）")
    # ---- 设备 ----
    parser.add_argument("--device", type=str, default="cuda",
                        help="训练设备：cuda（默认，第 0 张）/ 2 或 cuda:2（第 3 张）/ cpu。"
                             "多卡机器用它避开别人占用的卡")
    # ---- 训练规模/优化器 ----
    parser.add_argument("--epochs", type=int, default=120, help="训练结束的绝对轮次（默认 120，当前计划最多 120）")
    parser.add_argument("--batch-size", type=int, default=8, help="批大小（默认 8）")
    parser.add_argument("--lr", type=float, default=0.001, help="优化器初始化学习率；实际学习率由固定 LR_SCHEDULE 覆盖")
    parser.add_argument("--weight-decay", type=float, default=5e-2, help="AdamW 权重衰减")
    # ---- 损失 ----
    parser.add_argument("--gamma", type=float, default=32.0,
                        help="自适应加权损失的缩放系数 gamma（越大越聚焦难样本）")
    # ---- 数据加载 ----
    parser.add_argument("--sat", type=str, default="GF3",
                        help="卫星名（GF3/Radarsat/RCM/SEN/ALOS），自动发现 data_split 下该卫星所有场景")
    parser.add_argument("--data-root", type=str, default=DATA_ROOT,
                        help="3MOS 数据根目录，包含 data_split 和图像子目录；默认项目下的 3MOS_Data")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader 进程数；本机单进程较慢，可调到 2~4 提速")
    # ---- 保存/续训 ----
    parser.add_argument("--save-dir", type=str, default="checkpoints",
                        help="权重保存目录")
    parser.add_argument("--save-every", type=int, default=1,
                        help="每 N 轮保存一次权重（默认 1 = 每轮都存）")
    parser.add_argument("--resume", type=str, default=None,
                        help="从本版本 GF3 SO checkpoint 续训（校验实验与损失配置；"
                             "首次训练请留空）")
    parser.add_argument("--pretrain", type=str, default=None,
                        help="加载 FCMAE 自监督预训练骨干权重进行微调（与 --resume 互斥）")
    parser.add_argument("--no-wt", action="store_true",
                        help="关闭 WTConv 小波卷积（退回纯 2.18x 加深版做消融）")
    parser.add_argument("--checkpoint", action="store_true",
                        help="开启梯度检查点（8G 显存按需启用；32G/48G 服务器默认关闭）")
    # ---- 输出 ----
    parser.add_argument("--acc-plot", type=str, default="accuracy_vs_epoch.png",
                        help="训练集正确率随 epoch 变化图的保存路径")
    parser.add_argument("--val-plot", type=str, default="val_accuracy_vs_epoch.png",
                        help="验证集正确率随 epoch 变化图的保存路径")
    parser.add_argument("--val-seed", type=int, default=123,
                        help="验证集固定裁剪的随机种子（每个 epoch 保持一致）")
    parser.add_argument("--val-max-steps", type=int, default=None,
                        help="每轮验证最多用多少个 batch（None = 全量验证集；调试时可设小值）")
    parser.add_argument("--test-samples", type=int, default=200,
                        help="训练结束后小测试用的样本数")
    parser.add_argument("--test-result", type=str, default="test_result.png",
                        help="小测试可视化保存路径")
    # ---- 调试 ----
    parser.add_argument("--max-steps", type=int, default=None,
                        help="每 epoch 最多步数，用于快速验证；None 为完整训练")
    parser.add_argument("--log-every", type=int, default=100,
                        help="每 N 步打印一次进度（0 表示不打印）")
    parser.add_argument("--seed", type=int, default=0, help="全局随机种子")
    args = parser.parse_args()
    args.data_root = os.path.abspath(os.path.expanduser(args.data_root))
    if not 1 <= args.epochs <= LR_SCHEDULE[-1]["end_epoch"]:
        parser.error("epochs 必须在 1–120 之间，表示训练结束的绝对轮次")
    if args.batch_size <= 0 or args.save_every <= 0 or args.gamma <= 0:
        parser.error("batch-size、save-every、gamma 必须大于 0")
    if args.resume and args.pretrain:
        parser.error("--resume 与 --pretrain 不能同时指定")
    return args


def worker_init_fn(worker_id):
    """DataLoader worker 初始化：每个 worker 用独立种子初始化随机源。

    否则数据集对象被 pickle 复制到各 worker 时，全局 random/np.random 处于相同
    状态，会导致各 worker 产生相同的裁剪序列（且下一 epoch 重复）。
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)      # 数据增强的 Python 随机源（num_workers=0 时生效）
    np.random.seed(args.seed)   # 数据增强的 numpy 随机源（num_workers=0 时生效）
    # 注意：不开 cudnn.benchmark。本模型含大量 depthwise/grouped 卷积，
    # 开启 benchmark 会触发 cuDNN 逐层算法自动搜索，批大小较大时首步会卡顿数分钟。

    device = resolve_device(args.device)
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}  "
          f"CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER')}")
    print(f"device: {describe_device(device)}")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        print("注意：已设置 CUDA_VISIBLE_DEVICES，--device 的序号是可见列表内的逻辑序号")

    # ---- 启动时硬件信息 ----
    system_info = collect_system_info(num_workers=args.num_workers, batch_size=args.batch_size)
    print("=" * 60)
    print(format_system_info(system_info))
    print("=" * 60)

    print(f"batch_size={args.batch_size}  initial_lr_arg={args.lr}（实际使用 LR_SCHEDULE）  "
          f"weight_decay={args.weight_decay}  gamma={args.gamma}  (无人工噪声)")

    # ---- 训练集 ----
    split_dir = os.path.join(args.data_root, "data_split")
    print(f"sat={args.sat}  data_root={args.data_root}")
    pairs = load_pairs(split_files_for_sat(split_dir, args.sat, "train"), split_dir=split_dir)
    ds = GF3MatchDataset(pairs, data_root=args.data_root, seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True,
                        worker_init_fn=worker_init_fn)

    # ---- 验证集（固定裁剪，每轮复用同一份，不参与梯度） ----
    val_pairs = load_pairs(split_files_for_sat(split_dir, args.sat, "val"), split_dir=split_dir)
    if set(pairs) & set(val_pairs):
        raise ValueError("Train/validation pair overlap")
    val_ds = GF3MatchDataset(val_pairs, data_root=args.data_root, seed=args.val_seed, train=False)
    # 独立 generator：避免验证 worker 的播种消耗训练随机序列
    val_generator = torch.Generator().manual_seed(args.val_seed)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers,
                            worker_init_fn=worker_init_fn,
                            generator=val_generator)

    print(f"训练对总数: {len(pairs)}，验证对总数: {len(val_pairs)}，"
          f"每 epoch 批次数: {len(loader)}")

    model = RMSO_ConvNeXt(num_features=NUM_FEATURES)
    model.apply(init_weights)
    model.to(device)

    # AdamW：lr=0.001，weight_decay=5e-2
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    start_epoch = 0
    acc_history = new_acc_history()   # 训练集：{阈值: [每轮正确率]}
    val_history = []                  # 验证集：[{epoch, n, acc}]
    history = []                      # 完整逐轮记录（训练+验证+耗时），写入 json

    if args.resume:
        if os.path.isfile(args.resume):
            print(f"=> 加载 checkpoint {args.resume}")
            checkpoint = load_checkpoint_for_so(args.resume, device, args.gamma)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint["epoch"]

            # 兼容旧格式：acc_history 可能是 list（只有 @1px）
            loaded = checkpoint.get("acc_history", None)
            if isinstance(loaded, list):
                loaded = {"1": loaded}
            if isinstance(loaded, dict):
                acc_history = new_acc_history()
                for t in ACC_THRESHOLDS:
                    if str(t) in loaded:
                        acc_history[str(t)] = loaded[str(t)]
            val_history = checkpoint.get("val_history", [])
            history = checkpoint.get("history", val_history)
            print(f"   已恢复：从 epoch {start_epoch + 1} 继续训练")
        else:
            raise FileNotFoundError(args.resume)

    if start_epoch >= args.epochs:
        raise ValueError("--epochs 必须大于断点已完成轮次；例如从第 60 轮续训到 120 轮")
    initial_lr = set_epoch_lr(optimizer, start_epoch + 1)
    print(f"AdamW effective_start_lr={initial_lr:g}; lr_schedule={LR_SCHEDULE}")

    os.makedirs(args.save_dir, exist_ok=True)
    log_path = os.path.join(args.save_dir, "training_log.json")

    # ---- 资源监控（记录绝对峰值，不减基线）----
    resource_monitor = ResourceMonitor(num_workers=args.num_workers, device=device)
    monitor_info = resource_monitor.start()
    print(f"资源监控: CUDA={monitor_info['cuda_index']}, "
          f"nvidia-smi GPU={monitor_info['gpu_index']}, "
          f"UUID={monitor_info['gpu_uuid']}, 间隔={resource_monitor.interval}s", flush=True)

    total_start = time.time()

    for epoch in range(start_epoch, args.epochs):
        epoch_lr = set_epoch_lr(optimizer, epoch + 1)
        resource_monitor.set_epoch(epoch + 1)
        epoch_start = time.time()

        # ---- 训练一轮（梯度更新） ----
        metrics = train_one_epoch(model, loader, optimizer, device, args.gamma,
                                  args.max_steps, args.log_every)
        for t in ACC_THRESHOLDS:
            acc_history[str(t)].append(metrics["acc"][str(t)])

        # ---- 验证一轮（不参与梯度/参数更新） ----
        val = validate(model, val_loader, device, args.val_max_steps)
        val_history.append({"epoch": epoch + 1, **val})

        # ---- 计时 ----
        epoch_seconds = time.time() - epoch_start
        total_seconds = time.time() - total_start
        done = epoch + 1 - start_epoch
        avg_seconds = total_seconds / done
        eta_seconds = avg_seconds * (args.epochs - epoch - 1)
        epoch_resources = resource_monitor.end_epoch(epoch + 1)

        print(f"[epoch {epoch + 1}/{args.epochs}] "
              f"lr={epoch_lr:g}  loss={metrics['total']:.6f} "
              f"{_format_acc(metrics['acc'])}")
        print(f"[val   {epoch + 1}/{args.epochs}] n={val['n']} "
              f"clean {_format_acc(val['acc'])}")
        print(f"[time  {epoch + 1}/{args.epochs}] 本轮 {format_duration(epoch_seconds)}  "
              f"累计 {format_duration(total_seconds)}  "
              f"预计剩余 {format_duration(eta_seconds)}", flush=True)

        # 记录逐轮指标与耗时（训练 + 验证 + 本轮/累计时长）
        history.append({
            "epoch": epoch + 1,
            "lr": epoch_lr,
            "train": metrics,
            "val": val,
            "resources": epoch_resources,
            "epoch_seconds": epoch_seconds,
            "total_seconds": total_seconds,
        })

        # 每轮保存权重（默认 save_every=1），包含当前轮的完整历史
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(model, optimizer, epoch + 1, {**metrics, "val": val},
                            acc_history, args.save_dir,
                            val_history=val_history, total_seconds=total_seconds,
                            history=history,
                            extra_meta={"mode": SO_MODE, "experiment": SO_EXPERIMENT,
                                        "loss_config": loss_config(args.gamma),
                                        "lr_schedule": LR_SCHEDULE})

        # 每个 epoch 后更新训练集/验证集曲线，中途中断也不丢图
        plot_accuracy_history(acc_history, args.acc_plot)
        plot_validation_history(val_history, args.val_plot)

        with open(log_path, "w", encoding="utf-8") as f:
            json.dump({
                "system": system_info,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "data_root": args.data_root,
                "lr": args.lr,
                "effective_start_lr": initial_lr,
                "lr_schedule": LR_SCHEDULE,
                "mode": SO_MODE,
                "experiment": SO_EXPERIMENT,
                "loss_config": loss_config(args.gamma),
                "weight_decay": args.weight_decay,
                "gamma": args.gamma,
                "thresholds": list(ACC_THRESHOLDS),
                "total_seconds": total_seconds,
                "history": history,
            }, f, ensure_ascii=False, indent=2)

    total_seconds = time.time() - total_start
    print(f"训练集曲线已保存: {args.acc_plot}")
    print(f"验证集曲线已保存: {args.val_plot}")
    print(f"总训练时长: {format_duration(total_seconds)}")

    # ---- 资源使用汇总 ----
    resource_summary = resource_monitor.stop()
    report_path = os.path.join(args.save_dir, "resource_usage.json")
    save_report(report_path, system_info, resource_monitor, resource_summary)
    print("-" * 60)
    print(format_summary(resource_summary))
    print(f"资源监控明细: {report_path}")

    # 训练结束后小测试
    run_small_test(model, device, n_samples=args.test_samples,
                   seed=args.seed + 100, save_path=args.test_result, data_root=args.data_root)

    print("训练完成")


if __name__ == "__main__":
    main()
