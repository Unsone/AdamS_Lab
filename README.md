# AdamS_Lab

GPT-2 small（124M），WikiText-103 **raw**，Adam / 固定初始化 RMS 的 Adam-S 四点对照。实现规格见 [TASK_SPEC](repro/TASK_SPEC.md)。

当前交付是实现与 CPU 验证；**尚无双 V100 正式训练结果，不能宣称复现论文优势**。

## Linux / 双 V100 环境

Python 3.11，2 × V100 32GB，普通用户；每卡一个独立进程，每个进程 batch=32，不使用 DDP、梯度累积、bf16、外部 FlashAttention。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r repro/requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.get_arch_list()); assert "sm_70" in torch.cuda.get_arch_list(); assert torch.cuda.device_count() >= 2'
python -m unittest discover -s repro -p 'test_*.py' -v
python repro/prepare_wikitext103.py --out_dir data/wikitext103
python repro/prepare_wikitext103.py --out_dir data/wikitext103 --check
bash repro/run_grid.sh
```

PyTorch 固定为提供 cu124 的 2.6.0；SM70 的实际 wheel 架构检查为强制步骤。训练使用默认 SDPA 后端与 fp16 autocast + GradScaler。首次运行 BPE/数据准备需要联网。`data/wikitext103/metadata.json` 记录来源、实际 token 数和 SHA256，训练再次校验。

## 单独运行 / 续训

```bash
CUDA_VISIBLE_DEVICES=0 python repro/train.py \
  --data_dir data/wikitext103 --out_dir runs/adam_lr5e-5 \
  --optimizer adam --lr 5e-5 --max_iters 3150 --batch_size 32 \
  --block_size 1024 --warmup_iters 63 --eval_interval 250 --seed 1337 --dtype float16
# 同一命令追加 --resume 从最后的评估检查点继续；只加载自己信任的 checkpoint.pt。
# 整个矩阵续训：RESUME=1 bash repro/run_grid.sh
python repro/analyze.py --runs_dir runs --out_dir repro/results
```

GPU0 顺序跑 Adam @ 5e-5 / 1e-4，GPU1 顺序跑 Adam-S @ 2.5e-3 / 5e-3。各自的 console.log 保存完整初始化表与进度。一组失败后继续另一组，启动器最终以非零状态报告失败。

每组目录保存 config.json、s_table.csv、metrics.jsonl、relative_updates.jsonl、checkpoint.pt 和 result.json。config 记录初始化、数据散列、模型配置与环境；checkpoint 包含模型、优化器固定 s、GradScaler、采样器与随机状态。续训保持原定总步数和 cosine 周期，拒绝改超参或数据。保存最近检查点，未保存的步数会重放。

## 实验语义与限制

- 随机初始化 GPT-2 small；线性/embedding std=0.02，24 个残差投影 std=0.02/√24，LayerNorm γ=1、β=0，weight tying。固定尺度按独立参数张量计算；bias 显式继承同模块 weight 的 s，包含 LayerNorm β。不会对 tied embedding 重复更新。
- Adam 使用 torch.optim.Adam，双方 β=(0.9,0.999)、ε=1e-8、weight decay=0，无梯度裁剪。warmup=63 是规格的默认选择，并非声称论文给出了该值。
- 每步 32768 tokens；固定 3150 步是**近似 token 预算**，实际 raw+BPE token 数不保证恰好 1 epoch。采样器按 seed 打乱不重叠的 1024-token 上下文块，每块目标右移一个 token；不足一批时进入下一轮，不丢 batch。实际处理量/数据量由日志和 metadata 可追溯。
- 每 250 步及最后一步遍历整个 val.bin，按 token 加权计算 CE/ppl；验证无随机抽样，不消耗训练采样 RNG。比较**最终** val ppl，日志也保留中间最佳值。没有 test split 评估，不能把此处 val ppl 等同论文 test ppl。
- 每 10 步记录 train loss、调度 lr、unscale 后的全局梯度 L2 范数及 AMP 跳步数；每 50 步测量真实参数差值。层级指标以该层所有独立参数的平方范数之和计算。分母是更新前参数范数；零范数参数记录 null，层级合并时仍纳入更新量。
- 激活 checkpoint 和分块 loss projection 控制峰值显存；chunk 只切词表投影输入 token，每步仍一次 backward 和 optimizer step。数值/梯度等价性有 CPU 测试。V100 上实际显存和吞吐**尚未实测**，不可把实现完成当成硬件验收通过。
- fp16 梯度溢出交给 GradScaler 跳步并显式记录；非有限 loss 中止并记录 diverged。四组总步数包含 AMP 跳步，报告中显示跳步数量供审视。
- 汇总器仅在四组正式配置齐全、相同初始化/数据/采样顺序、相对更新采样完整且尺度比≥10时给差值判断。差值>0.5 是本任务的判据，单 seed 不能证明统计显著性。未运行项不填造出来的 ppl。

## 本地检查

```bash
python -m unittest discover -s repro -p 'test_*.py' -v
python repro/inspect_init.py
python repro/analyze.py
# 可选：四组 CLI 的小模型端到端检查（输出不进入正式结果目录）
python repro/smoke_test.py
python repro/analyze.py --runs_dir smoke/runs --out_dir smoke/results
```

测试涵盖 Adam 数值等价、尺度固定与配对、优化器状态恢复、初始化/因果遮罩、分块 CE 梯度、数据写入与采样、完整验证尾部，以及两种优化器中断后的逐参数精确续训。合成小模型 CPU 测试不构成语言建模结果。

参考：[PyTorch AMP](https://docs.pytorch.org/docs/2.6/notes/amp_examples.html)、[WikiText 数据源](https://huggingface.co/datasets/Salesforce/wikitext)、[nanoGPT 架构参考](https://github.com/karpathy/nanoGPT/blob/master/model.py)。本仓库实现未复制 nanoGPT 源文件。
