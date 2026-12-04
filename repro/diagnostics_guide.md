# 下载逐张量诊断数据

## 本次已完成的六组实验

旧版本没有记录每步的权重范数、逐张量梯度范数或绝对更新范数。这些历史无法从最终 checkpoint 精确恢复。已有：

- s_table.csv：初始化时每个独立参数张量的原始 RMS 与有效尺度。
- metrics.jsonl：每 10 步的 loss/lr/全模型梯度 L2 范数，及每 250 步的验证集指标。
- relative_updates.jsonl：每 50 步的逐张量、逐层相对更新。step=50 表示 w₅₀−w₄₉ 这**一个更新**，不是第 0 到 50 步的累计变化。
- scales.jsonl：固定/动态尺度版每 50 步供下一步使用的尺度。
- checkpoint.pt：最近一次保存的模型/优化器/RNG；旧 checkpoint 被覆盖，不包含完整轨迹，且没有保存原始梯度。

先导出已有数据。默认以独立随机种子 2026 抽取 16 个参数张量；六组同名张量使用同一名单。CSV 未记录的字段留空，不插值、不填零、不冒充每步历史。

```bash
.venv/bin/python repro/export_diagnostics.py --runs_dir runs --results_dir repro/results --out_dir exports/original --tensor_count 16 --tensor_seed 2026
```

下载 `exports/original/training_diagnostics.tar.gz`。包中包括 parameter_steps.csv.gz、manifest.json、配置/训练测试结果、全局 metrics 和汇总图表，不含 checkpoint 或全量原始逐张量日志。CSV 为选定张量的已观测记录；selected_scales.jsonl 另存这些张量已记录的尺度。初始化尺度表很小，保留完整表以供追溯。服务器原日志不会被删除。

## 每一步的统计需要补采重跑

训练入口增加 --tensor_stats_interval（0 禁用，1 每步）、--tensor_stats_count（默认 16，0 全部）和 --tensor_stats_seed（默认 2026）。仅当开启记录时写 tensor_selection.json 与 tensor_stats.jsonl。随机选择使用独立 RNG，不消耗模型/采样器 RNG。

建议沿用相同数据、seed、学习率、步数和精度，从初始化重新跑，并把诊断实验与本次结果分开保存。不要在已经完成的最后一步 checkpoint 上 --resume，指望补齐过去的记录。

单行启动示例（物理 GPU 1、2 必须仍归你可用）：

```bash
nohup env GPU_ADAM=1 GPU_ADAM_S=2 PYTHON=/data/yhu2/gzf/AdamS_Lab/.venv/bin/python TENSOR_STATS_INTERVAL=1 TENSOR_STATS_COUNT=16 TENSOR_STATS_SEED=2026 RUNS_DIR=runs_traced RESULTS_DIR=repro/results_traced bash /data/yhu2/gzf/AdamS_Lab/repro/run_grid.sh > /data/yhu2/gzf/AdamS_Lab/grid_traced.log 2>&1 < /dev/null &
```

脚本内部进入项目根目录。模型、优化器与学习率协议保持原配置；记录统计会增加计算、显存复制和磁盘写入成本。小模型测试验证记录开启/关闭时模型轨迹一致；GPU 重跑后仍需比较两次的指标、数据顺序与 checkpoint，不预先保证位级一致。

六组 × 3150 步 × 16 个张量 = 302,400 行逐张量统计。全部 148 个张量则为 2,797,200 行。gzip 压缩后的大小以实际输出为准；这里不保存每个元素的完整数组。

导出补采数据：

```bash
.venv/bin/python repro/export_diagnostics.py --runs_dir runs_traced --results_dir repro/results_traced --out_dir exports/traced --tensor_count 16 --tensor_seed 2026
```

下载 `exports/traced/training_diagnostics.tar.gz`。可直接解压 parameter_steps.csv.gz，用 pandas/read_csv 或其他 CSV 工具画图。manifest 记录每组实际行数、完整统计的步数与选中张量名称。

## CSV 字段与口径

| 字段 | 含义 |
| --- | --- |
| run / step / parameter / numel | 实验名、本次训练迭代编号、参数张量名、元素数 |
| weight_norm_before / weight_norm_after | 更新前后参数的 L2（矩阵为 Frobenius）范数 |
| weight_rms_before / weight_rms_after | 上述范数除以 √numel |
| grad_norm / grad_rms | 当前 minibatch 的原始梯度，经 GradScaler.unscale_ 后的 L2/RMS；不是 moments，也不是 scaled gradient |
| has_grad / grad_finite | 是否存在梯度，以及范数是否有限；非有限值记空，并保留状态标记 |
| update_norm | 实际参数差值 ‖w_after−w_before‖₂，不是理论优化方向或 lr×梯度的估计 |
| relative_update | update_norm / weight_norm_before；分母为零时留空，保留数学上的未定义值 |
| scale_used / scale_next | 本步实际使用的 s 与本步之后保存的下一步 s；Adam 两列均记为 1，表示没有额外缩放 |
| lr / skipped | 本步调度学习率、是否被 AMP 跳过；跳过步实际更新量为零 |
| record_source | tensor_stats 为新记录；legacy_relative_only 为旧版稀疏相对更新 |

weight tying 的 embedding 只出现一次，避免把同一个参数重复计算。随机样本可能包括 bias/LayerNorm 参数；名单固定保存到 tensor_selection.json。不要把未记录字段的空值与真正记录的零混为一谈。
