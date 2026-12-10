"""独立 SO（光学–原始 SAR，无人工噪声）训练入口。

与 train.py 的关系：
  - train.py 提供无噪声 SO 的数据集、模型前向、自适应加权损失、训练/验证循环；
  - 本文件只做「配置 + 日志 + 输出路径」的独立入口，调用 train.py 的 SO 训练循环。

训练内容：
  - 数据集返回 (opt, sar, gt)，不生成 RM(加噪 SAR)；
  - model_forward(opt, sar) 只计算一张光学–原始 SAR 的 SSD；
  - 损失只使用干净样本的自适应样本加权匹配损失（score=1-SSD，OSMNet 配置，gamma 默认 32）。

输出（与 checkpoints_revision 隔离）：
  checkpoints_so/epoch_N.pth      权重（含优化器、历史）
  checkpoints_so/config.json      本次运行配置快照
  checkpoints_so/history.json     逐轮训练/验证指标与耗时
  accuracy_vs_epoch_so.png        训练集正确率曲线
  val_accuracy_vs_epoch_so.png    验证集正确率曲线
  test_result_so.png              训练结束后的固定验证集小测试可视化

常用命令行参数（沿用 train.py 的 argparse）：
  --epochs（默认 120）/ --batch-size（默认 8）/ --weight-decay / --gamma
  学习率按绝对轮次使用 train.LR_SCHEDULE，--lr 只用于优化器初始化。
  --data-root（可指定外部 3MOS 数据目录）/ --num-workers / --save-every / --resume / --seed
  --save-dir / --acc-plot / --val-plot / --test-result / --test-samples

续训约定：
  - 首次 SO 实验不要传 --resume，否则可能误加载旧实验状态；
  - 后续续训只传 checkpoints_so/ 下由本入口保存的 epoch_*.pth；
  - 续训校验 GF3 实验标识与 OSMNet 损失配置，拒绝旧损失和其他数据集的断点；
  - 恢复优化器后、每轮训练前均按绝对轮次设置学习率，保留优化器动量状态。
"""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

sys.dont_write_bytecode = True

# 项目根目录：可用环境变量 RMSO_SOURCE_ROOT 覆盖
PROJECT = Path(os.environ.get('RMSO_SOURCE_ROOT', Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJECT))

# 必须在 import torch / 任何 CUDA 调用之前设置：
# 让 CUDA 设备序号与 nvidia-smi 的 PCI 顺序一致。
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import torch
from torch.utils.data import DataLoader

import train as original   # 复用无噪声 SO 的数据集、前向、损失与训练循环
from utils.resource_monitor import (
    ResourceMonitor, collect_system_info, format_system_info,
    format_summary, save_report,
)


def parse_args():
    """复用 train.py 的 parser，只把输出路径默认值切换到 SO 实验。"""
    args = original.parse_args()

    if args.save_dir == 'checkpoints':
        args.save_dir = 'checkpoints_so'
    if args.acc_plot == 'accuracy_vs_epoch.png':
        args.acc_plot = 'accuracy_vs_epoch_so.png'
    if args.val_plot == 'val_accuracy_vs_epoch.png':
        args.val_plot = 'val_accuracy_vs_epoch_so.png'
    if args.test_result == 'test_result.png':
        args.test_result = 'test_result_so.png'

    if args.gamma <= 0:
        raise ValueError('gamma must be positive')
    return args


def main():
    args = parse_args()

    # 固定所有随机源（可复现）
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = original.resolve_device(args.device)

    # ---- 启动时硬件信息 ----
    system_info = collect_system_info(num_workers=args.num_workers, batch_size=args.batch_size)
    print('=' * 60, flush=True)
    print(format_system_info(system_info), flush=True)
    print('=' * 60, flush=True)

    # ---- 数据集与加载器（无噪声：返回 opt, sar, gt）----
    split_dir = os.path.join(args.data_root, "data_split")
    train_files = original.split_files_for_sat(split_dir, args.sat, "train")
    val_files = original.split_files_for_sat(split_dir, args.sat, "val")
    use_wt = not args.no_wt
    experiment_name = original.so_experiment_name(args.sat, use_wt=use_wt)
    print(f"sat={args.sat}  data_root={args.data_root}", flush=True)
    print(f"train_splits={train_files}", flush=True)
    print(f"val_splits={val_files}", flush=True)
    pairs = original.load_pairs(train_files, split_dir=split_dir)
    val_pairs = original.load_pairs(val_files, split_dir=split_dir)
    if set(pairs) & set(val_pairs):
        raise ValueError('Train/validation pair overlap')   # 防止训练/验证泄漏

    ds = original.GF3MatchDataset(pairs, data_root=args.data_root, seed=args.seed)          # 每轮随机裁剪
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True,
                        worker_init_fn=original.worker_init_fn)

    # 验证集：固定裁剪（可复现）；shuffle=False 保证次序稳定
    val_ds = original.GF3MatchDataset(val_pairs, data_root=args.data_root, seed=args.val_seed, train=False)
    val_generator = torch.Generator().manual_seed(args.val_seed)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers,
                            worker_init_fn=original.worker_init_fn,
                            generator=val_generator)

    # ---- 模型与优化器 ----
    wt_levels = (0, 0, 0) if args.no_wt else tuple(int(v) for v in args.wt_levels.split(","))
    model = original.RMSO_ConvNeXt(
        num_features=original.NUM_FEATURES,
        use_checkpoint=args.checkpoint,
        wt_levels=wt_levels,
    )
    model.apply(original.init_weights)     # Kaiming 正态初始化
    if args.pretrain:
        if not Path(args.pretrain).is_file():
            raise FileNotFoundError(args.pretrain)
        original.load_fcmae_pretrain(model, args.pretrain, device)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    # ---- 断点续训 ----
    start_epoch = 0
    acc_history = original.new_acc_history()
    val_history = []          # [{epoch, n, acc}]
    history = []              # 逐轮完整记录
    if args.resume:
        if not Path(args.resume).is_file():
            raise FileNotFoundError(args.resume)
        # 校验当前卫星数据配置与新版损失，避免混入旧损失或其他卫星训练状态
        ck = original.load_checkpoint_for_so(args.resume, device, args.gamma, sat=args.sat)
        print(f'Resume OK: epoch={ck["epoch"]}, experiment={ck.get("experiment")}', flush=True)
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        start_epoch = ck['epoch']

        loaded = ck.get('acc_history', None)
        if isinstance(loaded, list):
            loaded = {'1': loaded}
        if isinstance(loaded, dict):
            for t in original.ACC_THRESHOLDS:
                if str(t) in loaded:
                    acc_history[str(t)] = loaded[str(t)]

        # 只保留 SO 格式的验证记录（旧的 clean/noise 记录无法画新曲线）
        val_history = [
            {'epoch': r['epoch'], 'n': r.get('n'), 'acc': r['acc']}
            for r in ck.get('val_history', []) if isinstance(r, dict) and 'acc' in r
        ]
        history = ck.get('history', val_history)

    if start_epoch >= args.epochs:
        raise ValueError('--epochs 必须大于断点已完成轮次；例如从第 60 轮续训到 120 轮')
    # 必须在 optimizer.load_state_dict() 之后执行，避免旧 lr 覆盖新计划。
    initial_lr = original.set_epoch_lr(optimizer, start_epoch + 1)

    # ---- 保存目录与配置快照 ----
    save = Path(args.save_dir)
    save.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        'project_root': str(PROJECT),
        'satellite': args.sat,
        'mode': original.SO_MODE,
        'experiment': experiment_name,
        'system': system_info,
        'resource_sample_interval_s': 1.0,
        'reference_size': 256,          # 光学参考图尺寸
        'template_size': 128,           # SAR 模板尺寸
        'similarity': '1 - original_reduced_ssd',
        'loss_config': original.loss_config(args.gamma),
        'lr_schedule': original.LR_SCHEDULE,
        'effective_start_lr': initial_lr,
        'loss': 'adaptive_sample_weight_loss(clean opt-SAR only)',
        'loss_weights': {'clean': 1.0, 'noise': 0.0, 'mse': 0.0},
        'osmnet_targets_margins': [1.25, -0.25, 0.75, 0.25],  # Yp, Yn, Δp, Δn
        'train_pairs': len(pairs),
        'val_pairs': len(val_pairs),
        'validation_pairs_sha256': hashlib.sha256(
            json.dumps(val_pairs).encode()).hexdigest(),
        'noise': None,
        'reproduction_note': 'No artificial noise; clean optical-SAR matching only.',
    }
    (save / 'config.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')

    history_path = save / 'history.json'
    if args.resume and history_path.is_file():
        # 续训时丢弃断点之后的历史记录，保持曲线连续
        history = [x for x in json.loads(history_path.read_text(encoding='utf-8'))
                   if x['epoch'] <= start_epoch]

    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}  "
          f"CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER')}", flush=True)
    print(f'device={original.describe_device(device)}; train={len(pairs)}; '
          f'val={len(val_pairs)}; steps/epoch={len(loader)}', flush=True)
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        print('注意：已设置 CUDA_VISIBLE_DEVICES，--device 的序号是可见列表内的逻辑序号',
              flush=True)
    print(f'Input=256/128, gamma={args.gamma}, clean-only adaptive loss; '
          f'AdamW effective_start_lr={initial_lr:g}, wd={optimizer.param_groups[0]["weight_decay"]}', flush=True)
    print(f'lr_schedule={original.LR_SCHEDULE}（按绝对轮次执行，覆盖 --lr）', flush=True)
    print('Starting from ' +
          (str(args.resume) if args.resume else 'fresh Kaiming initialization'), flush=True)

    # ---- 训练主循环 ----
    resource_monitor = ResourceMonitor(num_workers=args.num_workers, device=device)
    monitor_info = resource_monitor.start()
    print(f"资源监控: CUDA={monitor_info['cuda_index']}, "
          f"nvidia-smi GPU={monitor_info['gpu_index']}, "
          f"UUID={monitor_info['gpu_uuid']}, 间隔={resource_monitor.interval}s", flush=True)

    run_started = time.time()

    for epoch in range(start_epoch, args.epochs):
        epoch_lr = original.set_epoch_lr(optimizer, epoch + 1)
        resource_monitor.set_epoch(epoch + 1)
        started = time.time()

        # 一轮训练：只用干净光学–原始 SAR 的匹配损失
        metrics = original.train_one_epoch(model, loader, optimizer, device,
                                           args.gamma, args.max_steps, args.log_every)
        for t in original.ACC_THRESHOLDS:
            acc_history[str(t)].append(metrics['acc'][str(t)])

        print(f'[epoch {epoch+1}/{args.epochs}] lr={epoch_lr:g} loss={metrics["total"]:.6f} '
              f'{original._format_acc(metrics["acc"])}', flush=True)

        # 一轮全量固定验证（无噪声）
        print(f'Validating all {len(val_ds)} fixed pairs...', flush=True)
        val = original.validate(model, val_loader, device, args.val_max_steps)

        # ---- 计时 ----
        epoch_seconds = time.time() - started
        total_seconds = time.time() - run_started
        done = epoch + 1 - start_epoch
        eta_seconds = (total_seconds / done) * (args.epochs - epoch - 1)
        epoch_resources = resource_monitor.end_epoch(epoch + 1)

        row = {'epoch': epoch + 1, 'lr': epoch_lr, 'train': metrics, 'val': val,
               'resources': epoch_resources,
               'seconds': epoch_seconds, 'total_seconds': total_seconds}
        history.append(row)
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2),
                                encoding='utf-8')

        print(f'[val  {epoch+1}/{args.epochs}] n={val["n"]} '
              f'clean {original._format_acc(val["acc"])}', flush=True)
        print(f'[time {epoch+1}/{args.epochs}] '
              f'本轮 {original.format_duration(epoch_seconds)}  '
              f'累计 {original.format_duration(total_seconds)}  '
              f'预计剩余 {original.format_duration(eta_seconds)}', flush=True)

        val_history.append({'epoch': epoch + 1, **val})

        # 每 save_every 轮保存一次权重（默认每轮）
        if (epoch + 1) % args.save_every == 0:
            original.save_checkpoint(model, optimizer, epoch + 1,
                                     {**metrics, 'val': val}, acc_history, str(save),
                                     val_history=val_history, total_seconds=total_seconds,
                                     history=history,
                                     extra_meta={'mode': original.SO_MODE,
                                                 'satellite': args.sat,
                                                 'experiment': experiment_name,
                                                 'loss_config': original.loss_config(args.gamma),
                                                 'lr_schedule': original.LR_SCHEDULE})

        # 每轮更新训练集 / 验证集准确率曲线
        original.plot_accuracy_history(acc_history, args.acc_plot,
                                       title='训练集正确率随 epoch 变化（干净 SO）')
        original.plot_validation_history(val_history, args.val_plot)

    total_seconds = time.time() - run_started
    print(f'训练集曲线: {args.acc_plot}')
    print(f'验证集曲线: {args.val_plot}')
    print(f'总训练时长: {original.format_duration(total_seconds)}', flush=True)

    # ---- 资源使用汇总（停止采样线程后写文件）----
    resource_summary = resource_monitor.stop()
    report_path = save / 'resource_usage.json'
    save_report(report_path, system_info, resource_monitor, resource_summary)
    print('-' * 60, flush=True)
    print(format_summary(resource_summary), flush=True)
    print(f'资源监控明细: {report_path}', flush=True)

    # ---- 训练结束后的小测试与可视化 ----
    original.run_small_test(model, device, n_samples=args.test_samples,
                            seed=args.seed + 100, save_path=args.test_result,
                            data_root=args.data_root, sat=args.sat,
                            batch_size=min(args.batch_size, 6))
    print('Training complete.', flush=True)


if __name__ == '__main__':
    main()
