# AdamS_Lab

WikiText-103 上的 GPT-2 small 对照：Adam、论文固定尺度 Adam-S、用户新增动态尺度 Adam-S。支持分阶段学习率搜索，保留最初六组训练协议供追溯。

仓库内 repro/results 为本地待运行示例；实际 GPU 实验数据以服务器 runs 目录和其生成的报告为准，不能把代码通过测试当作复现性能优势。逐项核查与实现假设见 [paper_audit.md](repro/paper_audit.md)；旧 [TASK_SPEC](repro/TASK_SPEC.md) 仅供追溯。

逐张量、逐更新步的权重/梯度/更新范数记录与压缩导出见 [diagnostics_guide.md](repro/diagnostics_guide.md)。默认关闭；开启后默认以独立种子随机抽 16 个张量，六组共用同一名单。本次已完成的旧日志不能补出未记录的历史。

**细化学习率搜索与 9450 步训练**：见 [search_guide.md](repro/search_guide.md) 和 run_search.py。默认三种优化器各 12 档、每档 6300 步搜索，再各选前 2 档从头训练 9450 步，共 42 次运行。默认使用物理 0/2 号卡；测试只评估长训练按验证集选定的三个模型。已完成任务自动释放完整训练断点，六组长训练保留最佳模型和抽样统计；正常运行预计约 10–15 GB，并检查磁盘余量。指南提供保留总结的旧实验清理指令。旧两阶段方案需 --preset coarse，原 run_grid.sh 仍保留六组旧协议。

算力紧张时可用 **--preset economy --gpus auto**：候选各减为 6 个，总更新预算减少 40%，仍保留六组 9450 步长训练。服务器每 10 秒检查所有显卡，持续低负载 60 秒且剩余显存 ≥40 GiB 才派发，最多两组并行；无可用卡就等待，每组结束后重新选卡。详见同一指南。

## 三种优化器

| CLI optimizer | s 规则 | 两档峰值 lr |
| --- | --- | --- |
| adam | 标准 Adam，不额外乘尺度 | 5e-5 / 1e-4 |
| adam_s | 初始化 RMS，训练中固定 | 2.5e-3 / 5e-3 |
| adam_s_dynamic | 用保存的 s 更新，更新后重算该张量 RMS 作为下一步 s | 2.5e-3 / 5e-3 |

初始化时 bias 的 s 使用 --bias_scale（λ，默认 1）乘同模块 weight RMS；Algorithm 4 给了 λ 但未给实验值。固定版一直保留该值。动态版从第一次更新后，包含 bias 在内都用自身 RMS，不加下限；若精确为零则 s=0，可能冻结。动态版是用户新增扩展，不是论文 Adam-S。

## Linux 环境

Python 3.11，fp16 autocast + GradScaler，独立 GPU 进程，无 DDP、梯度累积或外部 flash-attn。以下 cu124 环境针对原 V100 服务器；新服务器需使用适配其 GPU/驱动的 wheel。只有实际设备为 SM70 时才要求 wheel 包含 sm_70，其他设备执行真实 CUDA kernel 检查。

从仓库根目录执行，每条命令为单行：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r repro/requirements.txt
python -c 'import torch; from repro.train import validate_cuda; validate_cuda(); print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list()); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'
python -m unittest discover -s repro -p 'test_*.py' -v
```

## 数据与六组训练

```bash
python repro/prepare_wikitext103.py --out_dir data/wikitext103
python repro/prepare_wikitext103.py --out_dir data/wikitext103 --check
python repro/inspect_init.py
nohup bash repro/run_grid.sh > grid.log 2>&1 &
```

数据准备需要联网，生成 train.bin、val.bin、**test.bin** 与 metadata.json。原来只有 train/val 的目录需重新准备，使 metadata 含测试集指纹。二进制均为 little-endian uint16。选择 raw-v1 是实现约定，不能声称论文明确指定 raw；数据和输出应放在服务器持久挂载目录。

GPU0 顺序跑两档 Adam，再跑动态版 2.5e-3；GPU1 顺序跑两档固定 Adam-S，再跑动态版 5e-3。完成后 GPU0 独立评估各组最终 checkpoint 的 test ppl，再汇总。单组失败不阻止其他点尝试，最终通过退出码报告失败。

默认选择物理 0/1 号卡。通过 GPU_ADAM / GPU_ADAM_S 明确指定两张可用卡；两条队列和训练后的测试评估均使用所选卡。不要仅在外层设置 CUDA_VISIBLE_DEVICES 来重映射，因为每个子进程会单独指定设备。例如使用物理 1/2 号卡：

```bash
GPU_ADAM=1 GPU_ADAM_S=2 nohup bash repro/run_grid.sh > grid.log 2>&1 &
```

```bash
tail -f grid.log
tail -f runs/adam_lr5e-5.console.log
```

单卡入口示例；其他方法只替换 optimizer/lr/out_dir，保持相同预算：

```bash
CUDA_VISIBLE_DEVICES=0 python repro/train.py --data_dir data/wikitext103 --out_dir runs/adam_s_dynamic_lr5e-3 --optimizer adam_s_dynamic --lr 5e-3 --max_iters 3150 --batch_size 32 --block_size 1024 --warmup_iters 63 --eval_interval 250 --seed 1337 --dtype float16
```

同一命令追加 --resume 从最后评估检查点继续；整套矩阵续训、独立测试及汇总：

```bash
RESUME=1 bash repro/run_grid.sh
CUDA_VISIBLE_DEVICES=0 python repro/evaluate_test.py --runs_dir runs --data_dir data/wikitext103
python repro/analyze.py --runs_dir runs --out_dir repro/results
```

仅加载自己信任的 checkpoint。新版本拒绝混用不一致的超参/数据与旧 checkpoint，建议使用新目录重新跑六组，避免混合不同代码版本：

```bash
RUNS_DIR=runs_v2 RESULTS_DIR=repro/results_v2 bash repro/run_grid.sh
```

## 训练与判读

- GPT-2 small：124,439,808 独立参数，12 层/12 头/768 维，context=1024，vocab=50257，weight tying。随机初始化；普通权重 std=0.02，残差投影 std=0.02/√24；LayerNorm γ=1、β=0，dropout=0。
- batch=32，3150 步，约 103,219,200 个 token 位置，不保证恰好一 epoch。seed=1337，相同初始权重/样本顺序；β=(0.9,0.999)，ε=1e-8；λ=1；weight decay=0，无梯度裁剪；warmup=63，cosine 降至峰值 10%。未公开项目均在 audit 中标为假设。
- 激活重计算与分块词表投影降低显存；每步仍一次完整 batch 的 backward/optimizer step。梯度等价性通过 CPU 测试；正式 GPU 显存与吞吐未实测。
- 每 250 步及最后一步遍历完整验证集；每 10 步记 loss/lr/unscale 后梯度范数/AMP 跳步；每 50 步记每张量和每层实际相对更新。尺度版额外记录下一步的各张量 s。
- AMP 跳过更新时，动态 s 同样不变；步数包含跳步。断点保存 s、动态模式、moments、GradScaler、采样器和 RNG。
- 训练只访问 train/val。测试入口始终评估最终 checkpoint；val/test 按 token 加权，覆盖尾部短块。按最终 val ppl 选每种优化器的 lr，再报告对应 test，不通过 test 调参。
- 论文表 1 是 **test ppl**：Adam @ 5e-5 为 22.20，Adam-S @ 5e-3 为 18.78。报告另列这两个锚点。只有 val 不能声称复现论文 test 效果；单 seed 不构成统计显著性结论。

各组保存 config.json、s_table.csv、metrics.jsonl、relative_updates.jsonl、尺度版 scales.jsonl、checkpoint.pt、result.json。测试保存 test_result.json，含数据指纹与训练结果指纹；汇总拒绝过期或测试集不一致的数据。summary.md/rel_update.png 中缺失与合成数据运行均明确标记。

## CPU 端到端检查

这些输出不进入正式结果；重复跑 smoke_test 时选新 root：

```bash
python repro/smoke_test.py --root smoke/v2
python repro/evaluate_test.py --runs_dir smoke/v2/runs --data_dir smoke/v2/data --device cpu --dtype float32
python repro/analyze.py --runs_dir smoke/v2/runs --out_dir smoke/v2/results
```

参考：[PyTorch AMP](https://docs.pytorch.org/docs/2.6/notes/amp_examples.html)、[WikiText](https://huggingface.co/datasets/Salesforce/wikitext)、[nanoGPT 架构参考](https://github.com/karpathy/nanoGPT/blob/master/model.py)。未复制 nanoGPT 源文件。
