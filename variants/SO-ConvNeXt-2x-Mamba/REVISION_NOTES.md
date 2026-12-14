# 当前 GF3 SO 训练配置

本目录使用 3MOS/GF3 的 plain、rural、urban、water 划分，训练干净光学–SAR 的 SO 网络。
输入保持光学 256×256、SAR 模板 128×128。它与 SEN1-2 的 192/128 实验不是同一数据设置。

## 本次修改

- `train.py`：损失与现有 OSMNet 配置一致，`score = 1 - q`；q 是现有 FFT 返回的简化 SSD（除以参考图面积、省略模板能量项），没有改为完整 SSD。
- 正样本权重 `relu(1.25 - score).detach()`，负样本权重 `relu(score + 0.25).detach()`；正/负 margin 为 0.75/0.25，gamma 默认为 32；正样本仍为 GT 的 3×3 邻域，边界截断。logsumexp/softplus 保持数值稳定。
- `model/RMSO_ConvNeXt.py`：将 `num_features` 传给 ASPP 的 `out_channels`。默认 8 通道时结构和权重形状不变；指定其他通道数时实际描述子通道数正确。沿通道的 L2 归一化保持原样。
- `train.py` 和 `train_revision.py`：默认训练到第 120 轮，batch size 为 8，共用以下绝对轮次学习率计划。加载断点的优化器状态后、每轮训练前重设 lr，保留动量等状态，防止旧 lr 覆盖计划。
- 配置和 checkpoint 记录损失版本与学习率计划，逐轮历史记录实际 lr。基础入口也在保存 checkpoint 前写入当轮历史，续训不再漏掉断点所在轮的历史。
- 续训检查 GF3 实验标识和完整损失配置，防止把旧版损失或 SEN1-2 权重当成本实验断点。旧权重仍可由测试脚本加载用于推理。

| 绝对轮次 | 学习率 |
| --- | --- |
| 1–60 | 0.001 |
| 61–80 | 0.0003 |
| 81–100 | 0.0001 |
| 101–120 | 0.00003 |

这是沿用现有实验 B 的训练方案，不代表论文公开了这份学习率计划。AdamW 的 weight_decay 仍为 0.05；没有添加人工噪声、MSE 项或新的归一化。
`--lr` 保留用于兼容旧命令，但实际训练学习率由 `train.py` 中的 `LR_SCHEDULE` 覆盖。
`--epochs` 表示结束的总轮次，不是额外增加的轮数；当前计划支持 1–120。需要其他计划时须相应修改计划和轮次范围。

## 运行

默认读取项目下的 `3MOS_Data/`；也可通过 `--data-root` 指向任意位置的数据目录，无须移动数据。该目录须包含原有 `data_split/` 和图像子目录。在新版代码所在项目目录激活已有 PyTorch 环境后运行：

```powershell
python -u .\train_revision.py --device cuda:0 --epochs 120 --batch-size 8
```

数据位于另一个项目目录时，例如：

```powershell
python -u .\train_revision.py --data-root "C:\Users\Kimi\Desktop\SO-ConvNeXt-main-before\3MOS_Data" --device cuda:0 --epochs 120 --batch-size 8 --save-dir checkpoints_so_gf3_osmnet_120
```

`train.py` 和 `train_revision.py` 都支持 `--data-root`；训练、验证和结束后的验证集小测试共用该路径，日志中记录实际绝对路径。相对数据路径按命令启动目录解析。续训和正式测试使用外部数据时也应传同一 `--data-root`。

第一次用新版损失从头训练，不带 `--resume`。若运行命令显式带有 `--batch-size 16`，也要改成 8，命令行值会覆盖默认值。
默认输出 `checkpoints_so/`，每轮保存权重，另有 `config.json`、`history.json` 和 `resource_usage.json`。
若另一台电脑已有旧实验输出，可通过 `--save-dir checkpoints_so_gf3_osmnet_120` 选择独立目录，并在测试时用同一目录。

新版训练中断后，例如从新版第 60 轮继续到 120：

```powershell
python -u .\train_revision.py --device cuda:0 --epochs 120 --batch-size 8 --resume .\checkpoints_so\epoch_60.pth
```

这会从第 61 轮开始，学习率为 0.0003。不是要求先单独训练 60 轮；直接运行首次命令即可自动完成全部 120 轮。
原有断点未保存随机数状态，恢复训练不保证逐位复现不中断的随机采样序列。

测试先根据本次验证集记录选轮次。以下以第 120 轮为命令示例，并非预先认定它最优：

```powershell
python -u .\test_gf3_regions.py --device cuda:0 --epoch 120 --checkpoint-dir .\checkpoints_so --batch-size 8
```

测试仍采用原来的 GF3 分区域流程、256/128 输入和 SSD argmin 匹配，输出各区域和总体 @3/6/10/20px 正确率、逐对匹配结果、耗时与资源记录。
请显式传 `--epoch` 或 `--ckpt`；测试脚本原有的无参数默认权重仍是旧实验 `checkpoints_revision/epoch_53.pth`。
学习率和损失变更是否提升准确率，需要重新训练后根据验证集和固定测试集结果判断。
