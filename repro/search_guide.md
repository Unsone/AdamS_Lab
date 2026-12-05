# 细化学习率搜索与 9450 步训练（双 A100）

本轮根据上一轮结果细化候选点，同时延长筛选训练，减少短预算排名变化的影响。默认输出到全新的 runs_refined，不混用 runs_overnight 的旧结果。

## 默认 refined 方案

| 阶段 | 每种方法候选数 | 每次步数 | 总次数 | 选择方式 |
| --- | --- | --- | --- | --- |
| screen | 12 | 6300 | 36 | 完整预算结束后按最佳验证 ppl 排序 |
| long | 搜索前 2 档 | 9450 | 6 | 从头训练，再按最佳验证 ppl 选择 lr/checkpoint |
| test | 每种方法的最终所选模型 | 推理 | 3 | test 不参与选择 |

- Adam 学习率：1e-4、1.5e-4、2e-4、2.5e-4、3e-4、4e-4、5e-4、6e-4、7e-4、8e-4、1e-3、1.2e-3。
- 固定/动态 Adam-S 学习率：0.01、0.015、0.02、0.025、0.03、0.035、0.04、0.045、0.05、0.055、0.06、0.07。

三种方法获得相同候选数、筛选名额和预算。长训练 warmup=189，搜索 warmup=126，均占 2%；各次 cosine 周期按自己的总步数降至峰值的 10%。所有长训练从相同随机初始化出发。模型、batch=32、context=1024、seed=1337、fp16、β/ε、weight decay=0 等沿用原设置。

9450 步处理 309,657,600 个 token 位置，约为当前训练集的 2.63 倍。增加步数不保证收敛，有限网格也不能证明全局最优学习率。报告仍会检查最优点是否在网格边界，以及长训练末期验证损失是否继续下降。筛选未进前二的学习率也可能在更长预算下反超。

每 500 步及最后一步遍历验证集。长训练每一步保存相同随机抽取的 16 个张量的权重范数、梯度范数、绝对/相对更新量及尺度；搜索不记录这份额外逐步统计。两阶段都保留原来每 50 步的相对更新/尺度记录。只保存统计量，不保存逐步完整张量。

## 时间与磁盘

总预算为 36×6300+6×9450=283,500 步，是上一轮两阶段方案的三倍。按此前约 1460 秒/3150 步，两张 A100 的基础估算约 18.3 小时；考虑负载和统计开销，可预留约 17–26 小时，不能保证一晚 10 小时完成。脚本不会到点杀掉任务。

默认 storage_policy=compact：

- 正在训练的任务保留最近 checkpoint.pt，可在中断后恢复；每次覆盖，不逐步累计。
- screen 不另存 best_model.pt；成功完成后删除 checkpoint.pt，保留配置、曲线、结果、日志和初始化尺度表。
- long 成功完成后删除完整 optimizer/RNG 断点，仅保留各组 best_model.pt；六个模型合计约 3 GB。逐步抽样统计保留用于下载。
- 删除发生在 result.json 标记 completed 之后，并写入 storage_cleanup.json。失败/中断任务保留断点。--resume 依据完成结果跳过已完成任务，不要求其断点仍存在。

两张卡正常运行时，模型、临时文件和日志预计约 10–15 GB；这是估算，不是严格上限。额外导出包、失败任务和其他写盘会增加占用。150 GB 可用空间足够本轮正常运行，无需保留全部 42 份训练状态。

默认 min_free_gb=10：启动任务前检查余量；保存前额外计入约四份参数大小作为临时文件预算，余量不足则报错，保留上次断点。此检查不是文件系统配额，同时发生的其他写盘仍可能降低余量。显式 --storage_policy keep 可保留全部断点，但会明显增大体积。

## 清理旧实验

旧 3150/6300 步实验仅保留总结。先更新代码，确认旧训练结束。以下每条命令均为单行，在服务器执行：

```bash
cd /data/yhu2/gzf/AdamS_Lab && git pull --ff-only
/data/yhu2/gzf/AdamS_Lab/.venv/bin/python /data/yhu2/gzf/AdamS_Lab/repro/prune_runs.py --project_root /data/yhu2/gzf/AdamS_Lab --run_dirs runs runs_traced runs_overnight --export_dirs exports --apply
df -h /data/yhu2/gzf/AdamS_Lab
```

清理仅针对上述存在的已识别目录：删除已结束运行的 checkpoint.pt、best_model.pt、同名临时文件，以及 tensor_stats.jsonl/relative_updates.jsonl/scales.jsonl；保留报告、曲线、metrics.jsonl、配置、结果、测试结果、s_table.csv 和抽样名单。exports 下具有有效 manifest 的导出目录也删除其中两份大压缩包，保留 manifest。数据集、虚拟环境和代码不会被清理。不删除整个文件夹，不跟随符号链接；发现活动训练/测试进程或 running 搜索则拒绝清理，未结束运行会跳过。

删除旧权重和细节后无法再次测试旧模型、恢复旧训练或重新导出旧逐步诊断。项目根目录 cleanup_summary.json 记录删除清单。省略 --apply 只预览。本地代码修改不能替服务器执行删除。

## 启动与检查

确认分配给你的物理 0、2 号卡仍空闲，再启动一次：

```bash
nohup /data/yhu2/gzf/AdamS_Lab/.venv/bin/python -u /data/yhu2/gzf/AdamS_Lab/repro/run_search.py --preset refined --data_dir /data/yhu2/gzf/AdamS_Lab/data/wikitext103 --out_dir /data/yhu2/gzf/AdamS_Lab/runs_refined --gpus 0,2 > /data/yhu2/gzf/AdamS_Lab/refined.log 2>&1 < /dev/null &
```

每张卡同时只有一个训练进程。36 次搜索全部结束后才选六组长训练，所以搜索阶段进度显示 6300 正常。不要重复启动指向同一目录的搜索。

```bash
/data/yhu2/gzf/AdamS_Lab/.venv/bin/python /data/yhu2/gzf/AdamS_Lab/repro/run_search.py --out_dir /data/yhu2/gzf/AdamS_Lab/runs_refined --status
tail -f /data/yhu2/gzf/AdamS_Lab/refined.log
du -sh /data/yhu2/gzf/AdamS_Lab/runs_refined
```

中断后以相同设置追加 --resume；完成任务跳过，有断点的未完成任务恢复。第一个断点前中断的任务会保留日志并跳过重试，需要另行处理或新建实验目录。

```bash
nohup /data/yhu2/gzf/AdamS_Lab/.venv/bin/python -u /data/yhu2/gzf/AdamS_Lab/repro/run_search.py --preset refined --data_dir /data/yhu2/gzf/AdamS_Lab/data/wikitext103 --out_dir /data/yhu2/gzf/AdamS_Lab/runs_refined --gpus 0,2 --resume >> /data/yhu2/gzf/AdamS_Lab/refined.log 2>&1 < /dev/null &
```

## 汇总和下载

报告为 runs_refined/report/summary.md、runs.csv、learning_curves.png。manifest.json 保存设置及数据指纹，long_jobs.json 保存筛选结果，selected_long.json 保存最终选择。测试读取所选 best_model.pt，写入 test_best_result.json。报告列出所有候选 final/best val、best step、跳步、耗时，失败点不会隐藏；完成候选不足 top_k 则拒绝进入长训练。

```bash
cat /data/yhu2/gzf/AdamS_Lab/runs_refined/report/summary.md
/data/yhu2/gzf/AdamS_Lab/.venv/bin/python /data/yhu2/gzf/AdamS_Lab/repro/run_search.py --out_dir /data/yhu2/gzf/AdamS_Lab/runs_refined --report_only
cd /data/yhu2/gzf/AdamS_Lab && .venv/bin/python repro/export_diagnostics.py --runs_dir runs_refined/long --results_dir runs_refined/report --out_dir exports/refined --tensor_count 16
```

下载 exports/refined/training_diagnostics.tar.gz，包含六组长训练的抽样统计压缩 CSV、配置、汇总及曲线，不打包权重或完整张量。另保存 manifest.json、long_jobs.json、selected_long.json。单 seed 结果后续仍需额外 seed 检验。

## 旧方案兼容

旧 18×3150 + 6×6300 流程保留为 --preset coarse。恢复旧 runs_overnight 必须选择 coarse 并沿用当时其他设置；refined 不会自动续跑或覆盖旧结果。旧 run_grid.sh 仍保持六组 3150 步协议。

## 算力紧张时：精简方案与自动等待

--preset economy 将每种算法候选数减为 6 个，搜索仍为 6300 步；各取前二，共六组 9450 步长训练。Adam 网格为 2e-4、3e-4、4e-4、5e-4、6e-4、8e-4；固定/动态 Adam-S 为 0.02、0.03、0.035、0.04、0.05、0.06。总预算 170,100 步，比 refined 少 40%；节省存储与逐步抽样设置不变。

--gpus auto 在服务器本地等待资源，无需电脑或 SSH 一直连接。每 10 秒读取所有卡的使用率和剩余显存，某卡所有连续采样至少 60 秒均满足使用率 ≤10%、剩余显存 ≥40 GiB 才派发任务；最多同时训练两组。一张卡符合就可以先开一组，不必等齐两张。训练/测试完成后重新选择，每组运行中不会迁移或中断。

这只是本次搜索内部的分配，不是集群资源锁；其他用户仍可使用同一张卡。脚本不停止其他进程。自动等待结束后，其他负载仍可能变化，因此不能保证独占或固定完成时间。没有满足条件的卡时只等待，不反复启动失败训练。监测错误会重试，并重置低负载计时。全部实验完成后，进程及检查自动结束，不会重复开启下一套实验。

```bash
nohup /data/yhu2/gzf/AdamS_Lab/.venv/bin/python -u /data/yhu2/gzf/AdamS_Lab/repro/run_search.py --preset economy --gpus auto --out_dir /data/yhu2/gzf/AdamS_Lab/runs_economy --data_dir /data/yhu2/gzf/AdamS_Lab/data/wikitext103 > /data/yhu2/gzf/AdamS_Lab/economy.log 2>&1 < /dev/null &
/data/yhu2/gzf/AdamS_Lab/.venv/bin/python /data/yhu2/gzf/AdamS_Lab/repro/run_search.py --out_dir /data/yhu2/gzf/AdamS_Lab/runs_economy --status
tail -n 30 /data/yhu2/gzf/AdamS_Lab/economy.log
```

GPU WAIT 表示排队，GPU ASSIGNED/START 才表示开始派发。gpu_wait_status.json 记录最近采样、低负载持续秒数和本搜索已分配的卡。--gpu_min_free_gb、--gpu_max_util、--gpu_idle_seconds、--gpu_poll_seconds 可调整门槛，--max_parallel 调整并发上限；这些资源参数不改变实验数学协议，可以在 --resume 时更换。

同一输出目录只能启动一个调度进程；不要将固定卡旧任务和自动等待的新任务同时启动。已有 economy 运行中断后，原命令加 --resume 恢复。
