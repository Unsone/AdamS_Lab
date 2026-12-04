# 任务说明：复现 Adam 与 Adam-S 在 GPT-2 / WikiText-103 上的对比

> 历史规格，保留供追溯。2026-12-04 已按用户要求核查论文并新增动态 RMS 版本；当前协议以 paper_audit.md 和 README 为准。本文中的四次训练、不做动态更新、只评估 val、3150 步等于一轮及目标 ppl 验收要求，不再代表当前实现或论文已确认设置。

> 这是一份可直接交给编码 agent 的实现规格。目标不是"跑通一个 LLM 训练脚本"，而是**产出一份能支撑结论的对照实验数据**：在 GPT-2 small 上，Adam-S 相对 Adam 是否、以及在哪些层尺度分布下有优势。

---

## 1. 背景与目标

待复现论文：《What to Keep and What to Simplify? Understanding Adam's Mechanism for Mitigating Class Imbalance》（匿名投稿）。

论文提出 **Adam-S**：在 Adam 的更新上乘一个**每张量固定的尺度因子** $s^{(l)}$，即该张量**初始化时的 RMS**。论文报告在 WikiText-103 上训练 GPT-2 时，Adam 的测试困惑度为 22.20，Adam-S 为 18.78。

**本任务只需要复现这两个优化器的对比**，不需要做 Adam-LDN、Adam-S-LDN、视觉任务、梯度正交性测量。

**成功标准**：产出一份表格，包含至少 4 次训练的 val ppl、超参、耗时，以及 $s^{(l)}$ 的分布报告，足以判断 Adam-S 的增益是否在本设置下真实存在。

---

## 2. 硬件与运行环境（已确定，不要更改）

| 项 | 值 |
| --- | --- |
| GPU | 2 × NVIDIA V100 32GB |
| CPU / 内存 | 8 核 / 64 GiB |
| OS | Linux 容器，bash，普通用户 |
| Python | 3.11 |
| CUDA | 12.5.1（驱动侧）；PyTorch 用 cu124 轮子 |
| 精度 | **fp16 + GradScaler**（V100 无 bf16 硬件） |

**环境约束（重要）**：

- V100 是 SM 7.0。装完 torch 后必须验证 `"sm_70" in torch.cuda.get_arch_list()`，否则会报 `no kernel image is available`。
- **不要使用 FlashAttention**（需 SM ≥ 8.0）。用 `F.scaled_dot_product_attention` 默认后端。
- **不要使用 DDP**。两张卡各跑一个独立进程，通过 `CUDA_VISIBLE_DEVICES` 分配。
- **不要使用 bf16**。`torch.autocast(dtype=torch.bfloat16)` 在 V100 上会静默走慢速路径或报错。

依赖：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install numpy tiktoken datasets
```

---

## 3. 数据

**来源**：HuggingFace `Salesforce/wikitext`，配置 `wikitext-103-raw-v1`（**必须是 raw 版本**）。

**为什么必须 raw**：论文用的是 GPT-2 BPE（vocab 50,257）。`wikitext-103-v1` 那个预分词版本用的是另一套 tokenization，词表对不上。

**处理**：用 `tiktoken.get_encoding("gpt2")` 对每行文本做 `encode_ordinary`，把所有 token 拼成扁平数组，存为 `uint16` 二进制文件（50257 < 65536）。

输出布局（与 nanoGPT 兼容）：

```
data/wikitext103/train.bin     # ≈ 1.03 亿 tokens，约 200 MB
data/wikitext103/val.bin
```

**参考实现已存在**：`AdamS_Lab/repro/prepare_wikitext103.py`（分块写入，避免一次性占用数 GB 内存）。可直接使用或参照重写。

**注意**：跳过纯空白行；`train.bin` 与 `val.bin` 都必须生成。

---

## 4. 模型

**GPT-2 small（124M）**，标准配置：

| 参数 | 值 |
| --- | --- |
| n_layer | 12 |
| n_head | 12 |
| n_embd | 768 |
| block_size（序列长度） | 1024 |
| vocab_size | 50257 |
| MLP 隐层 | 4 × 768 = 3072 |
| bias | 有（GPT-2 结构，`bias=True`） |
| weight tying | **有**：`lm_head.weight = wte.weight` |
| dropout | 0.0 |
| LayerNorm | Pre-LN，eps=1e-5 |

**初始化（关键，决定实验有没有意义）**：

- 所有线性层与 embedding 权重：$\mathcal{N}(0, 0.02)$
- **残差投影额外缩放**：`attn.c_proj` 与 `mlp.c_proj`（即 down_proj）的 std 改为 $0.02/\sqrt{2n_{layer}} = 0.02/\sqrt{24}$
- 所有 bias：0
- LayerNorm 的 $\gamma$：1，$\beta$：0

这条缩放不是可选项。它让 $s^{(l)}$ 在 0.004 / 0.02 / 1.0 三档之间拉开约 250 倍，**这正是 Adam-S 有东西可校正的前提**。若所有张量统一 0.02，$s$ 几乎处处相同，Adam-S 在数学上退化为"Adam 换一个学习率"，实验将不产生任何信息。

---

## 5. 优化器规格

### 5.1 Adam（基线）

直接用 `torch.optim.Adam`（或等价的 AdamW，`weight_decay=0`）。$\beta=(0.9, 0.999)$，$\epsilon=10^{-8}$。

### 5.2 Adam-S

对每个参数张量 $l$，在**初始化时**计算一次：

$$s^{(l)} = \sqrt{\frac{1}{N^{(l)}}\sum_n \left(w_{n,0}^{(l)}\right)^2}$$

训练中 $s^{(l)}$ **恒定不变**（这是论文的定义，不是笔误；不要改成动态更新）。

更新规则：

$$w_{t+1}^{(l)} = w_t^{(l)} - \eta_t \cdot s^{(l)} \cdot \frac{\hat m_t^{(l)}}{\sqrt{\hat v_t^{(l)}} + \epsilon}$$

**必须实现的细节**：

1. **零初始化张量的处理**：bias（初始为 0）与 LayerNorm 的 $\beta$（初始为 0）其 RMS 为 0，直接使用会让这些参数永久冻结。规则是**继承配对权重张量的 $s$**（即 bias 用同一个 Linear 的 weight 的 $s$）。
2. **必须在 `model.to(device)` 之后构造优化器**，否则 $s$ 与状态张量在错误的设备上。
3. **`state_dict()` 必须包含 $s$**，保证断点续训后行为一致。
4. 学习率语义变了：有效步长是 $\eta \cdot s$。GPT-2 初始化下 $\bar s \approx 0.02$，所以 **Adam-S 的 lr 大约是 Adam 的 100 倍**，不是笔误。

**参考实现已存在**：`AdamS_Lab/repro/adam_s.py`，附带单元测试 `test_adam_s.py`（验证 $s\equiv1$ 时与 AdamW 数值一致、步长缩放正确、零初始化继承、state_dict 往返）。可直接使用。

---

## 6. 训练协议

| 项 | 值 | 说明 |
| --- | --- | --- |
| batch size | 32 | 全局，单卡，不拆分 |
| 序列长度 | 1024 | 每步 32,768 tokens |
| 训练步数 | 3150 | = 1 epoch（1.03 亿 / 32768） |
| lr schedule | cosine 衰减到峰值的 10% | 周期按本次运行总步数 |
| warmup | 前 2%（63 步）线性 | 论文未说明，用此默认值并在报告中注明 |
| weight decay | **0.0** | 第一轮设为 0，避免与层缩放交互；在报告中注明 |
| 梯度裁剪 | 不使用 | 论文未提及 |
| 精度 | fp16 autocast + GradScaler | |
| seed | 1337，两个优化器一致 | 必须保证数据顺序完全相同 |
| 评估 | 每 250 步在 val.bin 上算 ppl | ppl = exp(平均交叉熵) |
| 日志 | 每 10 步记录 train loss、lr、梯度范数 | |

**必须记录的额外指标**（这是本实验的核心证据，不要省略）：

- 每个参数张量的 $s^{(l)}$（训练开始前打印一次完整表格）
- 每层的相对更新量 $\|\Delta w^{(l)}\| / \|w^{(l)}\|$，每 50 步采样一次

---

## 7. 实验矩阵

两卡并行，4 个 run：

| run | 优化器 | lr | 卡 |
| --- | --- | --- | --- |
| 1 | Adam | 5e-5 | GPU 0 |
| 2 | Adam | 1e-4 | GPU 0（顺序） |
| 3 | Adam-S | 2.5e-3 | GPU 1 |
| 4 | Adam-S | 5e-3 | GPU 1（顺序） |

lr 选择的理由：Adam 的 5e-5 是论文值，1e-4 是向上扩一档；Adam-S 的锚点是 $\eta_{Adam}/\bar s \approx 5\times10^{-5}/0.02 = 2.5\times10^{-3}$，论文用的是 5e-3。**不要给 Adam-S 试 5e-5 这类量级的 lr**（等于把步长缩 100 倍，是白跑）；也不要给 Adam 试 1e-2 这类量级（会立即发散）。

---

## 8. 交付物

```
repro/
├── prepare_wikitext103.py     # 数据预处理（已存在）
├── model.py                   # GPT-2 small，含指定初始化
├── adam_s.py                  # Adam-S 优化器（已存在）
├── test_adam_s.py             # 优化器单元测试（已存在）
├── train.py                   # 训练入口
├── run_grid.sh                # 4 个 run 的启动脚本（两卡并行）
├── analyze.py                 # 汇总图表与 ppl 表
└── results/
    ├── summary.md             # 结果表 + 结论
    ├── s_table.csv            # 每张量的 s^(l)
    └── rel_update.png         # 每层相对更新曲线（Adam vs Adam-S）
```

`train.py` 的 CLI：

```bash
python train.py \
  --data_dir data/wikitext103 \
  --out_dir runs/adam_lr5e-5 \
  --optimizer adam|adam_s \
  --lr 5e-5 \
  --max_iters 3150 \
  --batch_size 32 \
  --block_size 1024 \
  --warmup_iters 63 \
  --eval_interval 250 \
  --seed 1337 \
  --dtype float16
```

`results/summary.md` 必须包含：

| run | 优化器 | lr | 步数 | val ppl | 最终 train loss | 耗时 |
| --- | --- | --- | --- | --- | --- | --- |

以及一段 $s^{(l)}$ 的统计（min / median / max / max÷min）。

---

## 9. 验收与判读

**第一层（脚本正确性）**：

- Adam @ 5e-5 的 val ppl 应落在 **20–26** 区间。若在 60 以上，说明模型或数据管线有问题（大概率是 tokenization 或 tied weights 写错）。
- Adam-S 全程不出现 NaN/Inf。若在 lr=5e-3 时出现，记录为"该端过激"，不算失败，但要在报告中说明。

**第二层（$s$ 的分布）**：

- `max/min` **必须 ≥ 10**。若 < 3，在报告中明确标注"Adam-S 在本模型上无校正空间"，此时 ppl 差异不具解释力。

**第三层（结论）**：

- Adam-S 的最优 ppl 低于 Adam 的最优 ppl 且差距 > 0.5 → 优势成立。
- 差距在 ±0.5 内 → 无显著差异，报告"未复现出优势"，并附上 $s$ 分布与相对更新曲线作为解释。
- Adam 明显更好且四个点一致 → 检查第 10 节的两个高频错误后再下结论。

---

## 10. 已知的坑（按出问题概率排序）

1. **初始化没有做残差缩放**。这是最常见的根因，会让 $s$ 退化、实验失去意义。写完模型后**第一件事就是打印 $s$ 表**。
2. **Adam-S 沿用了 Adam 的学习率**。差 100 倍，模型几乎不动，表现为"loss 缓慢下降但收敛很差"。
3. **优化器在 `model.to(device)` 之前构造**。$s$ 会留在 CPU，或者 step 时报设备不匹配。
4. **零初始化参数没有继承 $s$**。所有 bias 和 LayerNorm $\beta$ 永久冻结，训练看起来正常但效果变差。
5. **用了 `wikitext-103-v1` 而不是 `-raw-v1`**。词表对不上，ppl 会明显偏高。
6. **uint16 写入时用了 `int64`**。文件大 4 倍，读取慢，且 nanoGPT 式 `np.memmap(..., dtype=np.uint16)` 会读出乱码。
7. **两个优化器的数据顺序不一致**。必须同 seed、同 sampler 状态。
8. **在 V100 上开了 bf16 或 flash-attn**。直接报错或跑出可疑结果。

---

## 11. 明确不要做的事

- 不要实现 Adam-LDN / Adam-S-LDN / 梯度正交性（MGO）测量。
- 不要引入 Prodigy、D-Adaptation、LAMB 等 lr-free 或 trust-ratio 优化器。
- 不要把 $s^{(l)}$ 改成动态更新（那是另一个优化器，会破坏可解释性）。
- 不要使用 DDP、ZeRO、梯度累积。
- 不要为了让 Adam-S 赢而做非对称调参（例如只给 Adam-S 多试 lr）。四个 run 的 lr 档位数必须相等。
- 不要在 1 epoch 结果不理想时直接加长训练，先排查第 10 节。

---

## 12. 参考资料

- 论文正文与附录（本地）：`Adam-LDN.pdf`、`Adam-LDN_Appendix.pdf`；中文全文翻译：`Adam-LDN 全文翻译.md`
- Adam-S 定义：正文式 (20)(21)；伪代码：附录 Algorithm 4
- 实验设置：附录 A.4（数据集、模型、优化器、cosine decay、2×V100）
- 结果目标：正文表 1（Adam 22.20 / Adam-S 18.78）
- 参考代码骨架：[nanoGPT](https://github.com/karpathy/nanoGPT)（`model.py` 的 `_init_weights` 即 GPT-2 官方初始化）
