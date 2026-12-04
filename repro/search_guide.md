# 两阶段学习率搜索（双 A100）

目标：让 Adam、固定 Adam-S、动态 Adam-S 各自在更合适的学习率和较长训练预算下比较。旧六组结果与旧启动器保留；本流程使用全新的 runs_overnight 目录。不存在通过有限搜索证明全局最优 lr 或保证收敛的承诺。

## 默认方案

| 阶段 | 每种方法候选数 | 每次步数 | 总次数 | 选择方式 |
| --- | --- | --- | --- | --- |
| screen | 6 | 3150 | 18 | 完整预算结束后按最佳验证 ppl 排序 |
| long | 短搜索前 2 档 | 6300 | 6 | 从头重新训练，再按最佳验证 ppl 选最终 lr/checkpoint |
| test | 长训练选出的 1 个模型 | 推理 | 3 | 只评估已选定模型，test 不参与搜索 |

学习率网格：

- Adam：5e-5、1e-4、2e-4、4e-4、8e-4、1.6e-3。
- 固定/动态 Adam-S：2.5e-3、5e-3、1e-2、2e-2、4e-2、8e-2。

三个优化器获得相同档数、筛选数量及各阶段预算。较高端点可能不稳定，失败会记录并继续尝试其他点；若某方法短训练完成不足 top_k 档，则停止进入长训练，避免静默缩减其候选预算。长训练中有失败候选时报告仍列出，可在有完整长训练结果的方法中选择，但不能把失败隐去。

长训练 6300 步是上一轮的两倍，不再默认四倍。按实际 train.bin 的 117,920,140 tokens，每组 long 处理 206,438,400 个 token 位置，约 1.75 倍训练集 token 数。步数增加不等于充分收敛；应观察学习曲线和预算边界。

warmup 统一为各次预算的 2%：screen=63、long=126；各次 cosine 周期均按各自总步数，末端 lr 为峰值 10%。模型、batch=32、context=1024、seed=1337、fp16、β/ε、weight decay=0 等沿用现有配置。所有 long 候选从相同随机初始化出发，不从 screen 的结束状态接着训练。

长训练默认每一步记录固定随机抽取的 16 个张量统计，短搜索关闭额外逐步诊断以节约开销。两阶段都保留每 50 步的原相对更新记录。完整验证改为每 500 步及最后一步，checkpoint 随验证保存；所有候选的评估频率一致。

## 时间和磁盘估算

总预算为 18×3150+6×6300=94,500 个更新步。两张卡理想均衡时，每张约 47,250 步，相当于初版六组总工作量的 5 倍。

按用户日志每组约 1460 秒/3150 步估计，基础总墙钟约 6.1 小时；用户实际报告六组不足一小时，则按该端到端测量推算基础量级为不足 5 小时。逐步统计、排队不均、存储和服务器负载会增加耗时，不能保证在固定 10 小时内完成。脚本不会到 10 小时自动杀掉训练。

checkpoint.pt 保存最近训练状态，best_model.pt 保存验证集最好的推理权重。每组约 2GB，24 组约 48GB，加上诊断日志和数据，建议至少留出约 60GB 可用磁盘。此为参数规模推算，实际以 du/df 为准。

## 更新和启动

先确认物理 1、2 号卡仍分配给你，且没有旧训练占用。以下命令均为单行。

```bash
cd /data/yhu2/gzf/AdamS_Lab && git pull --ff-only
df -h /data/yhu2/gzf/AdamS_Lab
nohup /data/yhu2/gzf/AdamS_Lab/.venv/bin/python -u /data/yhu2/gzf/AdamS_Lab/repro/run_search.py --data_dir /data/yhu2/gzf/AdamS_Lab/data/wikitext103 --out_dir /data/yhu2/gzf/AdamS_Lab/runs_overnight --gpus 1,2 > /data/yhu2/gzf/AdamS_Lab/search.log 2>&1 < /dev/null &
```

默认 18 次 screen 完成后才会选择 long，避免某些 lr 还未跑就作出选择；两个工作进程在所选 GPU 上取队列任务，一张卡同一时刻仅一个训练进程。所有训练子进程的控制台日志保存于对应阶段目录。中断时保留最近断点。

```bash
tail -f /data/yhu2/gzf/AdamS_Lab/search.log
/data/yhu2/gzf/AdamS_Lab/.venv/bin/python /data/yhu2/gzf/AdamS_Lab/repro/run_search.py --out_dir /data/yhu2/gzf/AdamS_Lab/runs_overnight --status
```

中断后使用完全相同设置追加 --resume；已完成任务跳过，未完成但有 checkpoint 的任务恢复。中断发生在第一个 checkpoint 之前的任务会保留日志并跳过重试，需要使用新的实验目录或另行处理该失败运行。不要重复启动两个指向同一输出目录的搜索。

```bash
nohup /data/yhu2/gzf/AdamS_Lab/.venv/bin/python -u /data/yhu2/gzf/AdamS_Lab/repro/run_search.py --data_dir /data/yhu2/gzf/AdamS_Lab/data/wikitext103 --out_dir /data/yhu2/gzf/AdamS_Lab/runs_overnight --gpus 1,2 --resume >> /data/yhu2/gzf/AdamS_Lab/search.log 2>&1 < /dev/null &
```

## 结果和诊断

最终查看 runs_overnight/report/summary.md、runs.csv、learning_curves.png。manifest.json 固定保存完整搜索设置和数据散列，long_jobs.json 记录短搜索选中的档位，selected_long.json 记录长训练按验证集选定的三组。测试只读取这三组 best_model.pt，保存为 test_best_result.json；旧流程仍默认评估最终 checkpoint，并保留原 test_result.json。

报告分别列出 final val、best val、best step、AMP 跳步和耗时。如果短搜索最优点仍在 lr 边界，或长训练末期验证 loss 仍下降，就提示当前范围/预算仍可能不足。这是下一轮决策信号，不是收敛定理。若长期曲线发生排名变化，短搜索未进入前二的 lr 仍可能被漏选；本两阶段方案是节省算力的近似搜索。

可在任意时刻重新生成已有部分结果报告：

```bash
/data/yhu2/gzf/AdamS_Lab/.venv/bin/python /data/yhu2/gzf/AdamS_Lab/repro/run_search.py --out_dir /data/yhu2/gzf/AdamS_Lab/runs_overnight --report_only
```

下载长训练抽样统计：

```bash
cd /data/yhu2/gzf/AdamS_Lab && .venv/bin/python repro/export_diagnostics.py --runs_dir runs_overnight/long --results_dir runs_overnight/report --out_dir exports/overnight --tensor_count 16
```

另保存 manifest.json、long_jobs.json、selected_long.json 以完整追溯搜索选择。高 lr 的发散记录和未完成点也应保留。该方案仍是单 seed 实验；有稳定优胜趋势后应再用额外 seed 检验。
