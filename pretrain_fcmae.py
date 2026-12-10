"""FCMAE 自监督预训练脚本（基于 ConvNeXt V2 官方预训练范式改编）。

特点：
  - 仅读取 3MOS data_split 下的 *_train.txt 划分，绝不接触 val / test 图像（零数据泄漏）
  - 支持单卫星（--sats RCM）或全卫星联合预训练（--sats ALL，自动汇总 GF3/Radarsat/RCM/SEN/ALOS）
  - 双分支 DualFCMAE 同时对光学分支 (ResNet_Opt) 与 SAR 分支 (ResNet_Sar) 做掩码重构预训练
  - 默认 128×128 随机裁剪 + patch_size=16 + mask_ratio=0.6 + norm_pix_loss=True + BF16 混合精度
  - 自动保存可直接被 train_revision.py --pretrain 加载的 RMSO_ConvNeXt 骨干权重：
      <save_dir>/fcmae_backbone_best.pth
      <save_dir>/fcmae_backbone_epoch_N.pth

示例：
  # 1. 全 5 颗卫星联合 FCMAE 自监督预训练
  python -u pretrain_fcmae.py --sats ALL --data-root D:\\dataset\\3MOS --epochs 50 --batch-size 8 --save-dir runs\\fcmae_all

  # 2. 单卫星（如 RCM）FCMAE 预训练
  python -u pretrain_fcmae.py --sats RCM --data-root D:\\dataset\\3MOS --epochs 100 --batch-size 8 --save-dir runs\\fcmae_rcm

  # 3. 预训练完成后，用 train_revision.py --pretrain 做下游匹配微调
  python -u train_revision.py --sat RCM --data-root D:\\dataset\\3MOS --epochs 120 --batch-size 4 --pretrain runs\\fcmae_all\\fcmae_backbone_best.pth
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))

import train as base_train
from model import DualFCMAE, RMSO_ConvNeXt
from utils.resource_monitor import (
    ResourceMonitor, collect_system_info, format_system_info,
    format_summary, save_report,
)

ALL_SATS = ("GF3", "Radarsat", "RCM", "SEN", "ALOS")


class FCMAEPretrainDataset(Dataset):
    """自监督预训练数据集：对光学图与 SAR 图分别做 crop_size×crop_size 随机裁剪与随机翻转。"""

    def __init__(self, pairs, data_root, crop_size=128):
        self.pairs = pairs
        self.data_root = data_root
        self.crop_size = crop_size
        self.to_tensor = T.ToTensor()

    def __len__(self):
        return len(self.pairs)

    def _random_crop_and_flip(self, img):
        w, h = img.size
        cs = self.crop_size
        if w > cs and h > cs:
            x = random.randint(0, w - cs)
            y = random.randint(0, h - cs)
            img = img.crop((x, y, x + cs, y + cs))
        elif w != cs or h != cs:
            img = img.resize((cs, cs), Image.BILINEAR)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
        return self.to_tensor(img)

    def __getitem__(self, idx):
        opt_rel, sar_rel = self.pairs[idx]
        opt = Image.open(os.path.join(self.data_root, opt_rel)).convert("L")
        sar = Image.open(os.path.join(self.data_root, sar_rel)).convert("L")
        return self._random_crop_and_flip(opt), self._random_crop_and_flip(sar)


def adjust_cosine_lr(optimizer, epoch_float, epochs, warmup_epochs, base_lr, min_lr=1e-6):
    """ConvNeXt V2 同款：线性 Warmup + 余弦退火学习率。"""
    if epoch_float < warmup_epochs:
        lr = base_lr * (epoch_float / max(warmup_epochs, 1e-6))
    else:
        progress = (epoch_float - warmup_epochs) / max(epochs - warmup_epochs, 1e-6)
        lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def collect_train_pairs(data_root, sats_arg):
    split_dir = os.path.join(data_root, "data_split")
    if len(sats_arg) == 1 and sats_arg[0].upper() == "ALL":
        sats = list(ALL_SATS)
    else:
        sats = list(sats_arg)

    all_pairs = []
    per_sat = {}
    for sat in sats:
        files = base_train.split_files_for_sat(split_dir, sat, "train")
        p = base_train.load_pairs(files, split_dir=split_dir)
        per_sat[sat] = len(p)
        all_pairs.extend(p)
    return sats, all_pairs, per_sat


def plot_loss(history, save_path):
    if not history:
        return
    eps = [h["epoch"] for h in history]
    plt.figure(figsize=(8, 5))
    plt.plot(eps, [h["loss"] for h in history], label="total")
    plt.plot(eps, [h["loss_opt"] for h in history], label="opt")
    plt.plot(eps, [h["loss_sar"] for h in history], label="sar")
    plt.xlabel("epoch")
    plt.ylabel("FCMAE MSE Loss (masked patches)")
    plt.title("FCMAE Self-Supervised Pretraining Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def parse_args():
    p = argparse.ArgumentParser(description="SO-ConvNeXt-WT 的 FCMAE 自监督预训练")
    p.add_argument("--sats", nargs="+", default=["ALL"],
                   help="参与预训练的卫星列表，例如 ALL 或 RCM 或 GF3 RCM ALOS")
    p.add_argument("--data-root", type=str, default=base_train.DATA_ROOT,
                   help="3MOS 数据根目录（需含 data_split/ 与卫星子目录）")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--bf16", action="store_true",
                   help="可选开启 BF16 混合精度（默认纯 FP32）")
    p.add_argument("--crop-size", type=int, default=128)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--mask-ratio", type=float, default=0.6)
    p.add_argument("--decoder-depth", type=int, default=1)
    p.add_argument("--decoder-embed-dim", type=int, default=64)
    p.add_argument("--no-norm-pix-loss", action="store_true",
                   help="关闭 patch 内像素归一化（默认开启，与 ConvNeXt V2 一致）")
    p.add_argument("--no-wt", action="store_true",
                   help="关闭 WTConv 小波卷积（用于纯 2.18x 加深版消融）")
    p.add_argument("--wt-levels", type=str, default="0,3,3",
                   help="各 stage 的 WTConv 分解级数（默认 0,3,3：浅层保精细边缘，深层用小波大感受野）")
    p.add_argument("--checkpoint", action="store_true",
                   help="开启梯度检查点（8G 显存按需启用；32G/48G 服务器默认关闭）")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--save-dir", type=str, default="runs/fcmae_pretrain")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--resume", type=str, default=None, help="续训完整 FCMAE checkpoint")
    p.add_argument("--max-steps", type=int, default=None, help="调试用：每轮最多步数")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = base_train.resolve_device(args.device)
    system_info = collect_system_info(num_workers=args.num_workers, batch_size=args.batch_size)
    print("=" * 60, flush=True)
    print(format_system_info(system_info), flush=True)
    print("=" * 60, flush=True)

    sats, pairs, per_sat = collect_train_pairs(args.data_root, args.sats)
    print(f"FCMAE Pretrain sats={sats}  total_train_pairs={len(pairs)}  per_sat={per_sat}", flush=True)

    ds = FCMAEPretrainDataset(pairs, data_root=args.data_root, crop_size=args.crop_size)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        worker_init_fn=base_train.worker_init_fn,
    )

    wt_levels = (0, 0, 0) if args.no_wt else tuple(int(v) for v in args.wt_levels.split(","))
    backbone = RMSO_ConvNeXt(
        num_features=base_train.NUM_FEATURES,
        use_checkpoint=args.checkpoint,
        wt_levels=wt_levels,
    )
    backbone.apply(base_train.init_weights)
    fcmae = DualFCMAE(
        backbone=backbone,
        num_features=base_train.NUM_FEATURES,
        decoder_depth=args.decoder_depth,
        decoder_embed_dim=args.decoder_embed_dim,
        patch_size=args.patch_size,
        mask_ratio=args.mask_ratio,
        norm_pix_loss=not args.no_norm_pix_loss,
    ).to(device)

    optimizer = torch.optim.AdamW(
        fcmae.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    start_epoch = 0
    best_loss = float("inf")
    history = []
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        fcmae.load_state_dict(ck["fcmae_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = ck["epoch"]
        best_loss = ck.get("best_loss", best_loss)
        history = ck.get("history", [])
        print(f"Resumed FCMAE from {args.resume} (epoch={start_epoch})", flush=True)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                **vars(args),
                "sats_resolved": sats,
                "per_sat_train_pairs": per_sat,
                "total_train_pairs": len(pairs),
                "mode": "FCMAE_PRETRAIN",
                "system": system_info,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    use_amp = args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    total_steps = len(loader) if args.max_steps is None else min(len(loader), args.max_steps)
    print(
        f"device={base_train.describe_device(device)}; steps/epoch={total_steps}; "
        f"crop={args.crop_size}, patch={args.patch_size}, mask_ratio={args.mask_ratio}, "
        f"norm_pix_loss={not args.no_norm_pix_loss}, bf16={use_amp}",
        flush=True,
    )

    monitor = ResourceMonitor(device=device, interval=1.0)
    t_start = time.time()
    monitor.start()
    try:
        for epoch in range(start_epoch + 1, args.epochs + 1):
            fcmae.train()
            t0 = time.time()
            sum_loss = sum_opt = sum_sar = 0.0
            n = 0

            for step, (opt, sar) in enumerate(loader):
                lr = adjust_cosine_lr(
                    optimizer,
                    (epoch - 1) + step / max(total_steps, 1),
                    args.epochs,
                    args.warmup_epochs,
                    args.lr,
                    args.min_lr,
                )
                opt = opt.to(device, non_blocking=True)
                sar = sar.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    loss, loss_opt, loss_sar = fcmae(opt, sar)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                b = opt.size(0)
                sum_loss += loss.item() * b
                sum_opt += loss_opt.item() * b
                sum_sar += loss_sar.item() * b
                n += b

                if args.log_every > 0 and (step + 1) % args.log_every == 0:
                    print(
                        f"  [ep {epoch}/{args.epochs}] step {step + 1}/{total_steps} "
                        f"lr={lr:.2e} loss={sum_loss/n:.4f} (opt={sum_opt/n:.4f}, sar={sum_sar/n:.4f})",
                        flush=True,
                    )
                if args.max_steps is not None and step + 1 >= args.max_steps:
                    break

            ep_loss = sum_loss / max(n, 1)
            ep_opt = sum_opt / max(n, 1)
            ep_sar = sum_sar / max(n, 1)
            ep_sec = time.time() - t0
            total_sec = time.time() - t_start

            rec = {
                "epoch": epoch,
                "lr": lr,
                "loss": ep_loss,
                "loss_opt": ep_opt,
                "loss_sar": ep_sar,
                "seconds": ep_sec,
                "total_seconds": total_sec,
            }
            history.append(rec)
            with open(save_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

            print(
                f"[FCMAE ep {epoch}/{args.epochs}] lr={lr:.2e} "
                f"loss={ep_loss:.4f} (opt={ep_opt:.4f}, sar={ep_sar:.4f}) "
                f"time={base_train.format_duration(ep_sec)}",
                flush=True,
            )

            backbone_payload = {
                "epoch": epoch,
                "mode": "FCMAE_PRETRAIN",
                "sats": sats,
                "loss": ep_loss,
                "model_state_dict": fcmae.backbone.state_dict(),
            }
            if ep_loss < best_loss:
                best_loss = ep_loss
                torch.save(backbone_payload, save_dir / "fcmae_backbone_best.pth")

            if epoch % args.save_every == 0 or epoch == args.epochs:
                torch.save(backbone_payload, save_dir / f"fcmae_backbone_epoch_{epoch}.pth")
                torch.save(
                    {
                        "epoch": epoch,
                        "best_loss": best_loss,
                        "fcmae_state_dict": fcmae.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "history": history,
                    },
                    save_dir / f"fcmae_full_epoch_{epoch}.pth",
                )
    finally:
        res_summary = monitor.stop()
        save_report(
            save_dir / "resource_usage.json",
            system_info,
            monitor,
            res_summary,
        )
        plot_loss(history, save_dir / "fcmae_loss.png")
        print(format_summary(res_summary), flush=True)


if __name__ == "__main__":
    main()
