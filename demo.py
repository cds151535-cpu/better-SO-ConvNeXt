# =============================================================================
# demo.py —— 推理演示：输入一对图像，输出匹配位置并可视化
#
# 流程：
#   1. 构建 RMSO_ConvNeXt 并加载预训练权重
#   2. 读入光学参考图 + SAR 模板图（灰度）
#   3. 对模板加噪得到展示用的"噪声图"（仅可视化，不参与匹配）
#   4. 前向提取特征 -> fft_match_batch 计算 SSD
#   5. argmin 得到最佳匹配左上角 (x, y)，把模板贴回参考图展示
#
# ---- 可调/可改 ----
#   --resume     权重路径（默认 weights/Pre-training-weight.pth）
#   --device     运行设备（cuda:0 / cpu）
#   image/opt3.png、image/sar3.png   输入图像（换图直接改这里）
#   注意：argmin 处的 SSD 是「模板左上角位置」，不是中心点。
# =============================================================================
import argparse
import os
import random
from warnings import simplefilter

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
from model import RMSO_ConvNeXt
from utils import fft_match_batch
# 噪声生成器已归档到 backups/；demo 仍保留噪声可视化，直接从归档模块导入。
from backups.noise_function import Addnoise

# 除掉相关不必要警告
simplefilter(action="ignore", category=FutureWarning)
simplefilter(action="ignore", category=UserWarning)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='PyTorch Configs')

    # 权重路径
    parser.add_argument('--resume',
                        default=
                        "weights/Pre-training-weight.pth",
                        type=str,
                        metavar='PATH',
                        help='path to latest checkpoint (default: none)')
    # Device options
    parser.add_argument('--device',
                        default='cuda:0',
                        help='device id (i.e. 0 or 0,1 or cpu)')
    args = parser.parse_args()

    if torch.cuda.is_available():
        cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True

    # ---- 模型构建与权重加载 ----
    model = RMSO_ConvNeXt()
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"=> loading checkpoint {args.resume}")
            checkpoint = torch.load(args.resume)
            # 官方权重用 'state_dict' 键；训练脚本保存的用 'model_state_dict'
            model.load_state_dict(checkpoint['state_dict'])
        else:
            print(f"=> no checkpoint found at {args.resume}")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"using {device} device.")
    model = model.to(device)

    # switch to evaluate mode
    model.eval()
    with torch.no_grad():
        data_ref = Image.open('image/opt3.png').convert('L')
        data_tem = Image.open('image/sar3.png').convert('L')
        data_tNoise = Addnoise(data_tem)
        Tensor_ref = transforms.ToTensor()(data_ref).squeeze()
        Tensor_tem = transforms.ToTensor()(data_tem).squeeze()

        # 增加 batch 与通道维： (H, W) -> (1, 1, H, W)
        Tensor_ref = Tensor_ref.unsqueeze(0).unsqueeze(0)
        Tensor_tem = Tensor_tem.unsqueeze(0).unsqueeze(0)

        # 双输入前向：返回光学特征与 SAR 特征
        out_ref, out_t = model(Tensor_ref.to(device=device), Tensor_tem.to(device=device))

        # FFT 加速 SSD：输出 (1, H-128+1, W-128+1)，按 [y, x] 索引
        out = fft_match_batch(out_ref, out_t)

        for j, temp in enumerate(out.cpu()):
            # 获取最佳匹配点坐标（SSD 最小值处）
            index = np.unravel_index(temp.argmin(), temp.shape)
            y = index[0]   # 第 1 维 = 高 = y
            x = index[1]   # 第 2 维 = 宽 = x

    fig, axes = plt.subplots(1, 4, figsize=(60, 30))  # 1行多列
    titles = ['Reference Image', 'Template Image', 'Noisy Image', 'Matching Image']
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=60)
    axes[0].imshow(data_ref, cmap='gray')
    axes[1].imshow(data_tem, cmap='gray')
    axes[2].imshow(data_tNoise, cmap='gray')
    paste_img = data_ref.copy()
    paste_img.paste(data_tNoise, (x, y))
    axes[3].imshow(paste_img, cmap='gray')
    for ax in axes:
        ax.axis('off')
    plt.show()
    print("done!")
