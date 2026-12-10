# =============================================================================
# 用 test_template_matching.txt 里 GF3 的显式真值 (x, y) 逐场景统计匹配成功率
#
# 数据格式（每行）：
#   光学相对路径  SAR相对路径  x  y
#   其中 (x, y) 是 128x128 模板在 SAR 图上的左上角裁剪位置（已给定真值）
#
# 与 test_revision.py 的区别：
#   这里不做随机裁剪，直接按文件给定坐标裁剪，因此结果完全确定、无随机性。
#
# ---- 可调参数 ----
#   CKPT        要评测的权重
#   THRESHOLDS  命中判定阈值（像素，L2 距离）
#   BATCH       批大小（显存不够就调小）
#   CROP        模板边长（默认 128，必须与训练一致）
#   TXT         真值文件路径
#   TOP_N       每个场景随机抽取的高误差样本数
#   TOP_POOL    高误差候选池比例（按 L2 从大到小取前 TOP_POOL）
#   SEED        随机抽样种子（固定后每次结果可复现）
#
# ---- 新增输出（相对 CKPT 文件名自动生成目录）----
#   <OUT_DIR>/region_metrics.txt          逐场景/总体指标 + 耗时统计
#   <OUT_DIR>/timing.json                 整次测试各阶段累计耗时（不记录区域/batch计时）
#   <OUT_DIR>/resource_usage.json        整次测试资源峰值、平均利用率及硬件配置
#   <OUT_DIR>/all_matches.csv             每对图像的 gt、预测坐标与 L2 距离
#   <OUT_DIR>/top_matches.csv             每个场景被选中的高误差样本及距离
#   <OUT_DIR>/<scene>_top{TOP_N}.png      每场景 5 对：光学图红框=预测位置、
#                                         绿框=真值位置；右侧为 SAR 真值模板
# =============================================================================
import argparse
import csv
from contextlib import contextmanager
import json
import math
import warnings
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torchvision.transforms as T
from matplotlib.patches import Rectangle
from PIL import Image

from model import RMSO_ConvNeXt
from utils import fft_match_batch
from utils.resource_monitor import (
    RESOURCE_SAMPLE_INTERVAL, ResourceMonitor, collect_system_info,
    format_system_info, format_summary, save_report,
)

# 数据集目录：默认放在项目根目录下的 3MOS_Data/（与本文件同级）
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = str(PROJECT_ROOT / "3MOS_Data")
TXT = os.path.join(DATA_ROOT, "test_template_matching.txt")
CKPT = "checkpoints_revision/epoch_53.pth"   # 默认权重；可用 --ckpt 或 --epoch 覆盖
THRESHOLDS = [3, 6, 10, 20]                  # ← 改这里换阈值
BATCH = 8                                     # 显存不足时调小
CROP = 128                                    # 模板边长，须与训练一致
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

TOP_N = 5                                     # 每个区域抽取的高误差样本数
TOP_POOL = 0.10                               # 高误差候选池比例（前 10%）
SEED = 42                                     # 随机抽样种子
OUT_DIR = f"test_gf3_regions_{Path(CKPT).stem}"

# 中文字体（缺失时 matplotlib 会回退到默认字体，不影响结果）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def parse_sat(txt, sat='GF3'):
    """解析指定卫星行，返回 {scene: [(opt_rel, sar_rel, x0, y0), ...]}（内部转为 0-indexed 坐标）。"""
    scenes = {}
    with open(txt, 'r', encoding='utf-8') as f:
        for ln in f:
            p = ln.split()
            if len(p) != 4:
                continue
            segs = p[0].replace('\\', '/').split('/')
            if segs[0] != sat:
                continue
            opt_rel, sar_rel = p[0], p[1]
            # 测试真值坐标为 1-indexed（1~128），转为 0-indexed（0~127）以与 F3Net eval_test.py 一致
            x, y = int(p[2]) - 1, int(p[3]) - 1
            scene = segs[segs.index('opt') + 1] if 'opt' in segs else segs[-2]
            scenes.setdefault(scene, []).append((opt_rel, sar_rel, x, y))
    return scenes


def parse_gf3(txt):
    """兼容旧调用，默认解析 GF3。"""
    return parse_sat(txt, 'GF3')


def _sync(device):
    """GPU 计时前同步，避免把异步 kernel 的时间漏掉。"""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


EVAL_STAGES = {
    'image_read_decode_s': '图像读取与解码',
    'preprocess_s': '灰度转换、裁剪、ToTensor',
    'stack_s': 'CPU batch 堆叠',
    'host_to_device_s': 'CPU 到测试设备传输',
    'forward_s': '模型前向',
    'fft_match_s': 'FFT 匹配',
    'argmin_to_cpu_s': 'argmin 与预测索引回传 CPU',
    'metrics_records_s': '距离、准确率和逐样本记录',
    'overhead_s': '循环及计时开销',
}


@contextmanager
def measure(timings, key, device=None):
    # 前一个 GPU 阶段结束时已经同步；前后同步也防止未来调用引入串账。
    if device is not None:
        _sync(device)
    started = time.perf_counter()
    try:
        yield
    finally:
        if device is not None:
            _sync(device)
        timings[key] = timings.get(key, 0.0) + time.perf_counter() - started


def data_path(relative):
    return os.path.join(DATA_ROOT, relative.replace('\\', '/'))


def read_image(relative):
    # PIL.open 是延迟解码：load() 必须留在读取计时范围内。
    with Image.open(data_path(relative)) as image:
        image.load()
        return image.copy()


def stage_breakdown(stages, elapsed, pairs):
    return [dict(stage=key, label=EVAL_STAGES.get(key, key), seconds=value,
                 percent=100 * value / elapsed if elapsed else None,
                 ms_per_pair=1000 * value / pairs if pairs else None)
            for key, value in sorted(stages.items(), key=lambda item: item[1], reverse=True)]


def evaluate(items, model, device):
    """保留原匹配算法，返回准确率、逐对结果及阶段累计耗时；不保存 batch 计时。"""
    transform = T.ToTensor()
    correct = {t: 0 for t in THRESHOLDS}
    total, records = 0, []
    stages = {key: 0.0 for key in EVAL_STAGES}
    _sync(device)
    eval_start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(items), BATCH):
            chunk = items[i:i + BATCH]
            opt_l, sar_l, gts = [], [], []
            for opt_rel, sar_rel, x, y in chunk:
                with measure(stages, 'image_read_decode_s'):
                    opt_img, sar_img = read_image(opt_rel), read_image(sar_rel)
                with measure(stages, 'preprocess_s'):
                    opt_img, sar_img = opt_img.convert('L'), sar_img.convert('L')
                    sar_crop = sar_img.crop((x, y, x + CROP, y + CROP))
                    opt_l.append(transform(opt_img))
                    sar_l.append(transform(sar_crop))
                    gts.append((x, y))
            with measure(stages, 'stack_s'):
                opt_cpu, sar_cpu = torch.stack(opt_l), torch.stack(sar_l)
            with measure(stages, 'host_to_device_s', device):
                opt_b, sar_b = opt_cpu.to(device), sar_cpu.to(device)
            with measure(stages, 'forward_s', device):
                opt_feat, sar_feat = model(opt_b, sar_b)
            with measure(stages, 'fft_match_s', device):
                ssd = fft_match_batch(opt_feat, sar_feat)
            # 保持原有逐样本 argmin/int 的执行方式，计入逐次 GPU→CPU 等待。
            for j, (x, y) in enumerate(gts):
                with measure(stages, 'argmin_to_cpu_s'):
                    w = ssd.shape[2]
                    fidx = int(ssd[j].view(-1).argmin())
                with measure(stages, 'metrics_records_s'):
                    xp, yp = fidx % w, fidx // w
                    dist = ((xp - x) ** 2 + (yp - y) ** 2) ** 0.5
                    for threshold in THRESHOLDS:
                        if dist <= threshold:
                            correct[threshold] += 1
                    total += 1
                    opt_rel, sar_rel, _, _ = chunk[j]
                    records.append(dict(opt_rel=opt_rel, sar_rel=sar_rel,
                                        gt_x=x, gt_y=y, pred_x=xp, pred_y=yp, dist=dist))
    elapsed = time.perf_counter() - eval_start
    stages['overhead_s'] = max(0.0, elapsed - sum(stages.values()))
    timing = dict(elapsed_s=elapsed, stages_s=stages)
    return correct, total, records, timing



def _draw_box(ax, xy, color, label):
    """在图上画一个 CROP×CROP 的框；框靠近顶部时把标签放进框内，避免被裁掉。"""
    ax.add_patch(Rectangle(xy, CROP, CROP, fill=False, edgecolor=color, linewidth=2.2))
    inside = xy[1] < 15
    ax.text(xy[0] + 4, xy[1] + (5 if inside else -4), label, color=color,
            fontsize=10, fontweight='bold',
            va='top' if inside else 'bottom', ha='left',
            bbox=dict(facecolor='black', alpha=0.45, pad=1.2, edgecolor='none'))


def visualize_high_error(scene, records, out_dir, n=TOP_N, pool_ratio=TOP_POOL, seed=SEED):
    """从该区域 L2 最高的 pool_ratio 样本中随机抽 n 对，画预测/真值框。

    返回被选中的记录列表。
    """
    if not records:
        return []
    ranked = sorted(records, key=lambda r: r['dist'], reverse=True)
    pool_size = max(n, int(round(len(ranked) * pool_ratio)))
    pool = ranked[:min(pool_size, len(ranked))]
    scene_hash = sum(ord(c) for c in scene)   # 稳定的场景哈希（不用内置 hash，避免随机化）
    rng = random.Random(seed + scene_hash)
    chosen = rng.sample(pool, min(n, len(pool)))
    chosen.sort(key=lambda r: r['dist'], reverse=True)

    nrow = len(chosen)
    fig, axes = plt.subplots(nrow, 2, figsize=(9, 3.6 * nrow), squeeze=False)
    for row, r in enumerate(chosen):
        opt = read_image(r['opt_rel']).convert('L')
        sar = read_image(r['sar_rel']).convert('L')

        ax = axes[row][0]
        ax.imshow(opt, cmap='gray')
        # 红框 = 模型预测位置（错误匹配）；绿框 = 真值位置
        _draw_box(ax, (r['pred_x'], r['pred_y']), 'red',
                  f"pred ({r['pred_x']},{r['pred_y']})")
        _draw_box(ax, (r['gt_x'], r['gt_y']), 'lime',
                  f"gt ({r['gt_x']},{r['gt_y']})")
        ax.set_title(f"{scene} | {os.path.basename(r['opt_rel'])}  L2={r['dist']:.2f}px",
                     fontsize=11)
        ax.set_xlim(0, opt.width)
        ax.set_ylim(opt.height, 0)
        ax.axis('off')

        ax = axes[row][1]
        ax.imshow(sar, cmap='gray')
        _draw_box(ax, (r['gt_x'], r['gt_y']), 'lime', 'gt template')
        ax.set_title(f"SAR: {os.path.basename(r['sar_rel'])}", fontsize=11)
        ax.set_xlim(0, sar.width)
        ax.set_ylim(sar.height, 0)
        ax.axis('off')

    fig.suptitle(f'{scene}: {nrow} high-L2 pairs  (red=pred, green=gt)',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    path = os.path.join(out_dir, f'{scene}_top{nrow}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  已保存可视化: {path}')
    return chosen


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='GF3 分区域测试与分阶段耗时分析')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--ckpt', help='指定 checkpoint 文件路径')
    group.add_argument('--epoch', type=int, help='测试指定轮次，与 --checkpoint-dir 配合')
    parser.add_argument('--checkpoint-dir', default='checkpoints_so', help='--epoch 对应权重目录')
    parser.add_argument('--sat', default='GF3', help='卫星名（GF3/Radarsat/RCM/SEN/ALOS）')
    parser.add_argument('--batch-size', type=int, default=BATCH)
    parser.add_argument('--device', default=str(DEVICE), help='cpu / cuda / cuda:1 等')
    parser.add_argument('--data-root', default=DATA_ROOT)
    parser.add_argument('--txt', help='真值文件；默认 DATA_ROOT/test_template_matching.txt')
    parser.add_argument('--out-dir', help='结果目录；默认包含 checkpoint 父目录名和文件名')
    parser.add_argument('--resource-interval', type=float, default=RESOURCE_SAMPLE_INTERVAL,
                        help='资源采样间隔（秒，默认 1）；记录整次测试汇总')
    parser.add_argument('--warmup-batches', type=int, default=1, help='CUDA 预热次数；单独计时')
    parser.add_argument('--skip-visualization', action='store_true', help='跳过高误差绘图，单独分析评测性能')
    parser.add_argument('--no-wt', action='store_true', help='测试关闭 WTConv 的 2.18x 纯加深版权重')
    parser.add_argument('--wt-levels', type=str, default='0,3,3', help='各 stage 的 WTConv 级数（默认 0,3,3；测旧权重可传 2,3,3）')
    args = parser.parse_args(argv)
    if not math.isfinite(args.resource_interval) or args.resource_interval <= 0:
        parser.error('resource-interval 必须为有限正数')
    if args.batch_size <= 0 or args.warmup_batches < 0:
        parser.error('batch-size 必须大于 0，warmup-batches 不能小于 0')
    if args.epoch is not None and args.epoch <= 0:
        parser.error('epoch 必须大于 0')
    args.ckpt = args.ckpt or (str(Path(args.checkpoint_dir) / f'epoch_{args.epoch}.pth')
                              if args.epoch is not None else CKPT)
    args.txt = args.txt or str(Path(args.data_root) / 'test_template_matching.txt')
    args.out_dir = args.out_dir or f'test_gf3_regions_{Path(args.ckpt).parent.name}_{Path(args.ckpt).stem}'
    return args


def write_csv(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    global CKPT, BATCH, DEVICE, DATA_ROOT, TXT, OUT_DIR
    script_start = time.perf_counter()
    args = parse_args(argv)
    CKPT, BATCH, DEVICE = args.ckpt, args.batch_size, torch.device(args.device)
    DATA_ROOT, TXT, OUT_DIR = args.data_root, args.txt, args.out_dir
    if not Path(CKPT).is_file():
        raise FileNotFoundError(f'找不到权重: {CKPT}；请用 --ckpt 或 --epoch/--checkpoint-dir 指定')
    if not Path(TXT).is_file():
        raise FileNotFoundError(f'找不到真值文件: {TXT}')
    if DEVICE.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('指定了 CUDA，但当前环境没有可用 CUDA')
    os.makedirs(OUT_DIR, exist_ok=True)
    # 本脚本直接串行读图，没有 DataLoader worker，实际 num_workers 为 0。
    system_info = collect_system_info(num_workers=0, batch_size=BATCH)
    print(format_system_info(system_info))
    monitor = ResourceMonitor(num_workers=0, interval=args.resource_interval, device=DEVICE)
    monitor_info = monitor.start()
    print(f"测试资源监控: CUDA={monitor_info['cuda_index']}, "
          f"nvidia-smi GPU={monitor_info['gpu_index']}, UUID={monitor_info['gpu_uuid']}")
    run_info = dict(ckpt=str(Path(CKPT).resolve()), requested_epoch=args.epoch, epoch=None,
                    device=str(DEVICE), status='running',
                    scope='模型创建前开始，包含权重加载、预热、所有区域评测、可视化、结果与 timing.json 保存；'
                          '不包含硬件信息采集、模块导入及 resource_usage.json 自身写入。')
    try:
        _run_test(args, script_start, run_info)
        run_info['status'] = 'completed'
    except BaseException as exc:
        run_info['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        run_info['error_type'] = type(exc).__name__
        raise
    finally:
        # 测试失败或 Ctrl+C 时也停止采样并尝试保存已经采集的资源统计。
        try:
            summary = monitor.stop()
            report_path = Path(OUT_DIR) / 'resource_usage.json'
            save_report(report_path, system_info, monitor, summary,
                        run_type='test', run_info=run_info)
            print(format_summary(summary))
            print(f'测试资源汇总已保存: {report_path}')
        except Exception as report_error:
            if run_info['status'] == 'completed':
                raise
            warnings.warn(f'保存测试资源报告失败: {report_error}')


def _run_test(args, script_start, run_info):
    setup = {}
    with measure(setup, 'model_init_s'):
        wt_levels = (0, 0, 0) if getattr(args, 'no_wt', False) else tuple(int(v) for v in args.wt_levels.split(','))
        model = RMSO_ConvNeXt(num_features=8, wt_levels=wt_levels)
    with measure(setup, 'checkpoint_read_s', DEVICE):
        ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    if args.epoch is not None and ckpt.get('epoch') != args.epoch:
        raise ValueError(f'权重内容轮次 {ckpt.get("epoch")} 与请求的 {args.epoch} 不一致')
    with measure(setup, 'load_state_dict_s', DEVICE):
        model.load_state_dict(ckpt['model_state_dict'])
    with measure(setup, 'model_to_device_s', DEVICE):
        model.to(DEVICE).eval()
    model_load_s = sum(setup.values())
    epoch = ckpt.get('epoch')
    run_info['epoch'] = epoch
    print(f'加载 {CKPT}（epoch {epoch}），device={DEVICE}，batch={BATCH}')
    with measure(setup, 'parse_truth_s'):
        scenes = parse_sat(TXT, args.sat)
    order = sorted(scenes.keys())
    if not order:
        raise ValueError(f'真值文件中没有 {args.sat} 的测试数据')
    setup['cuda_warmup_s'] = 0.0
    if DEVICE.type == 'cuda' and args.warmup_batches:
        with measure(setup, 'cuda_warmup_s', DEVICE), torch.no_grad():
            dummy_opt = torch.zeros(BATCH, 1, 256, 256, device=DEVICE)
            dummy_sar = torch.zeros(BATCH, 1, CROP, CROP, device=DEVICE)
            for _ in range(args.warmup_batches):
                opt_feat, sar_feat = model(dummy_opt, dummy_sar)
                fft_match_batch(opt_feat, sar_feat)
            del dummy_opt, dummy_sar, opt_feat, sar_feat
    overall = {t: 0 for t in THRESHOLDS}
    n_all = 0
    all_records, selected_records = [], []
    totals = {key: 0.0 for key in EVAL_STAGES}
    sum_elapsed = sum_viz = 0.0
    metric_lines = [f'SAT: {args.sat}', f'CKPT: {CKPT} (epoch {epoch})', f'DEVICE: {DEVICE}, BATCH: {BATCH}',
                    f'THRESHOLDS: {THRESHOLDS}', f'TOP_N={TOP_N}, TOP_POOL={TOP_POOL}, SEED={SEED}']
    for scene in order:
        items = scenes.get(scene, [])
        if not items:
            print(f'{scene}: 无数据')
            continue
        correct, total, records, timing = evaluate(items, model, DEVICE)
        cells = ' '.join(f'@{t}px={correct[t] / total:.2%}' for t in THRESHOLDS)
        line = f'{scene}: pairs={total} {cells}'
        print(line)
        metric_lines.append(line)
        for t in THRESHOLDS:
            overall[t] += correct[t]
        n_all += total
        sum_elapsed += timing['elapsed_s']
        for key in EVAL_STAGES:
            totals[key] += timing['stages_s'][key]
        chosen = []
        if not args.skip_visualization:
            viz_start = time.perf_counter()
            chosen = visualize_high_error(scene, records, OUT_DIR)
            sum_viz += time.perf_counter() - viz_start
        selected_records.extend(dict(scene=scene, **row) for row in chosen)
        all_records.extend(dict(scene=scene, **row) for row in records)
    ranking = stage_breakdown(totals, sum_elapsed, n_all)
    overall_line = f'overall: pairs={n_all} ' + ' '.join(f'@{t}px={overall[t] / n_all:.2%}' for t in THRESHOLDS)
    print(overall_line)
    metric_lines.extend([overall_line, '', '[timing]',
                         f'model_load_s={model_load_s:.6f}',
                         f'cuda_warmup_s={setup["cuda_warmup_s"]:.6f}',
                         f'parse_truth_s={setup["parse_truth_s"]:.6f}',
                         f'evaluation_s={sum_elapsed:.6f}', f'visualization_s={sum_viz:.6f}',
                         'stage, seconds, evaluation_percent, ms_per_pair'])
    for stage in ranking:
        line = f"{stage['stage']}, {stage['seconds']:.6f}, {stage['percent']:.2f}%, {stage['ms_per_pair']:.6f}"
        metric_lines.append(line)
        print(line)
    metric_lines.extend(['', '整次测试各阶段累计耗时见 timing.json，不保存逐区域或逐 batch 计时。',
                         '含结果写盘的测试总耗时、结果保存总耗时见 timing.json。'])
    fields = ['scene', 'opt_rel', 'sar_rel', 'gt_x', 'gt_y', 'pred_x', 'pred_y', 'dist']
    output_start = time.perf_counter()
    write_csv(Path(OUT_DIR) / 'all_matches.csv', all_records, fields)
    write_csv(Path(OUT_DIR) / 'top_matches.csv', selected_records, fields)
    Path(OUT_DIR, 'region_metrics.txt').write_text('\n'.join(metric_lines) + '\n', encoding='utf-8')
    output_write_s = time.perf_counter() - output_start
    gpu_name = torch.cuda.get_device_name(DEVICE) if DEVICE.type == 'cuda' else None
    payload = dict(
        schema_version=4, ckpt=str(Path(CKPT).resolve()), epoch=epoch, device=str(DEVICE),
        gpu_name=gpu_name, batch=BATCH, thresholds=THRESHOLDS,
        data_root=str(Path(DATA_ROOT).resolve()), truth_file=str(Path(TXT).resolve()),
        warmup_batches=args.warmup_batches if DEVICE.type == 'cuda' else 0,
        visualization_enabled=not args.skip_visualization,
        pairs=n_all,
        setup_stages_s=setup,
        evaluation_stages_s=totals,
        setup_s=sum(setup.values()), evaluation_s=sum_elapsed,
        visualization_s=sum_viz, output_write_s=output_write_s,
        evaluation_stage_breakdown=ranking,
        ms_per_pair=1000 * sum_elapsed / n_all,
        pairs_per_s=n_all / sum_elapsed if sum_elapsed else None,
        notes=[
            '所有时间单位为秒，perf_counter 墙钟计时；GPU 传输/前向/FFT 阶段前后同步。'
            'GPU 阶段包含 CPU 调度和等待，不是纯 kernel 时间；CPU 模式下计算全部在 CPU。',
            '细分计时和后台资源采样会增加测量开销，用于定位瓶颈，不等同于未插桩的最大吞吐。',
            'argmin_to_cpu_s 保留逐样本 argmin + int 的原实现，包含 GPU→CPU 同步等待。',
            '预热独立计时，不计入正式评测；末尾不足整批的 batch 可能仍有首次形状初始化开销。',
            '仅记录整次测试的累计耗时，覆盖所有已测试区域和 batch；评测阶段占比以 evaluation_s 为分母。',
            'checkpoint_read_s 包含反序列化及 map_location 设备放置，不仅是磁盘读取。',
            'visualization_s 为所有区域的样本选择、读图、绘图、PNG 保存及关闭图形的累计总耗时。'
            'output_write_s 为两个匹配 CSV 和指标 TXT 保存的合计耗时，不重复包含 PNG 保存。',
            '写盘时间为应用层写入/关闭文件时间，不代表强制刷入物理磁盘的时间。',
        ],
    )
    payload['script_total_s'] = time.perf_counter() - script_start
    payload['script_total_note'] = '从 main 开始，包含预热、评测、绘图、TXT/CSV 写盘；不含模块导入及最后 timing.json 自身写入。'
    phases = dict(setup_s=sum(setup.values()), evaluation_s=sum_elapsed,
                  visualization_s=sum_viz, output_write_s=output_write_s)
    phases['other_s'] = max(0.0, payload['script_total_s'] - sum(phases.values()))
    payload['other_s'] = phases['other_s']
    payload['end_to_end_breakdown'] = stage_breakdown(phases, payload['script_total_s'], n_all)
    timing_path = Path(OUT_DIR) / 'timing.json'
    timing_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"测试总耗时 {payload['script_total_s']:.3f}s（不含 timing.json 自身写入），结果目录: {OUT_DIR}")


if __name__ == '__main__':
    main()
