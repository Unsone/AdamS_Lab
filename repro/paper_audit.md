# 论文对照与当前协议（2026-12-04）

来源：用户提供的 `Adam-LDN.pdf` 正文 PDF 第 6 页（式 20、21、表 1），以及 `Adam-LDN_Appendix.pdf` PDF 第 2 页（Algorithm 2、4）、第 6–7 页（A.4）。旧 TASK_SPEC 不作为论文证据。

## 已确认项

| 项目 | 论文证据 | 当前实现 |
| --- | --- | --- |
| 任务 | 表 1，WikiText-103 语言建模 | 一致；仅 Adam、固定 Adam-S，加用户要求的动态扩展 |
| 模型 | A.4：标准 GPT-2，embedding dimension 768 | GPT-2 small，12 层/12 头/768 维，其余细节采用常见 GPT-2 配置 |
| 上下文/词表 | A.4：1024，BPE，50257 | 一致，tiktoken GPT-2 BPE |
| batch | 表 1：32 | 每个独立进程 batch=32 |
| 学习率锚点 | 表 1：Adam 5e-5，Adam-S 5e-3 | 均保留，各加一档邻近学习率 |
| 固定尺度 | 式 20、Algorithm 4：初始化参数 RMS | 每个独立参数张量初始化计算，训练中固定 |
| bias | 正文：借用相邻权重尺度；Algorithm 4：λ × 相邻权重尺度 | 按同模块 weight 配对，新增 --bias_scale，默认 λ=1 |
| Adam 矩估计 | Algorithm 2、4：一阶/二阶矩和 bias correction | 一致；ε=1e-8 为实现选择 |
| 调度 | A.1、A.4：cosine decay | 一致；warmup、最低比例为实现假设 |
| 指标 | 表 1、A.4：**test** perplexity | 原实现只有 val；已补 test.bin 和独立 evaluate_test.py |
| 硬件 | A.4：实验主要在 2×V100 | 双卡独立进程；用户换服务器后按实际 GPU 检查 CUDA |

表 1：Adam test ppl=22.20，Adam-S test ppl=18.78，差 3.42。式 21 本身是 **Adam-S-LDN**，不能直接当作 Adam-S 更新公式；Adam-S 以附录 Algorithm 4 为准。

## 论文未充分公开的设置

提供的正文和 A.4 未交代足以确定以下项目的配置：训练步数/epoch、是否加载预训练权重、GPT-2 初始化细节、β 和 ε 实验值、bias λ 实验值、warmup、cosine 最低比例、weight decay、梯度裁剪、dropout、seed、精度、具体数据串接及评估上下文协议。Algorithm 4 未写 ε；ε=1e-8 是数值稳定选择。

保留以下可追溯假设，不擅自增加训练预算追赶目标：

- 随机初始化 GPT-2 small；普通权重 std=0.02，残差投影 std=0.02/√24；weight tying；dropout=0；Pre-LN eps=1e-5。
- 3150 步，batch=32，context=1024，共约 103,219,200 个 token 位置，不保证恰好一 epoch。
- Adam β=(0.9,0.999)、ε=1e-8；bias λ=1；weight decay=0；无梯度裁剪；seed=1337；warmup=63；cosine 最低为峰值 10%。
- 数据为 Salesforce/wikitext 的 wikitext-103-raw-v1；跳过空白行，逐行 encode_ordinary 后直接拼接，不另加分隔符/EOS。
- 论文未明确 raw/预处理版本；词表 50257 本身不能证明必须 raw。对预处理文本再次 BPE 也能使用同一词表，只是输入序列不同。raw 是本实现约定。
- val/test 将 token 流切成不重叠的 1024 上下文，覆盖每个 next-token target；末尾短块按 token 加权。论文未给出能确认完全一致的滑窗评估细节。

缺少作者训练配置或代码时，这是明确假设下的受控对照，不能保证复现绝对 test ppl。旧规格的“3150 步=一轮”“Adam val ppl 必须 20–26，否则管线有错”不是论文结论。尺度比 10、差值 0.5 也只是旧任务启发式，不是显著性检验。取消残差缩放不会自动使全部张量尺度相同，因为 LayerNorm γ 仍初始化为 1。

## 六组实验与测试协议

| optimizer CLI | 两档峰值 lr | 定位 |
| --- | --- | --- |
| adam | 5e-5 / 1e-4 | 论文基线及邻近档 |
| adam_s | 2.5e-3 / 5e-3 | 论文固定尺度版本及邻近档 |
| adam_s_dynamic | 2.5e-3 / 5e-3 | 用户动态扩展，与固定版相同调参预算 |

六组共享初始参数、训练样本顺序、预算和评估协议。训练只读 train/val。结束后 evaluate_test.py 独立评估各组**最终 checkpoint**；analyze.py 用最终 val ppl 选择每种优化器的学习率，随后报告对应 test ppl。另列论文两档原始学习率的 test ppl，不通过 test 最小值挑选赢家。

test_result.json 记录测试文件 SHA256、训练结果文件 SHA256 和 checkpoint 步数。汇总拒绝过期测试结果，并核查测试集指纹一致；缺少 test 时不能把 val 改善称为论文 test 效果；单 seed 不能声称统计显著性。

## 用户新增动态尺度的精确定义

w₀ 为初始化权重；s₀ 与固定版相同，bias 用 λ×配对 weight RMS。第 t 次更新使用保存的 sₜ：

`w_(t+1) = w_t - lr_t * s_t * m_hat_t / (sqrt(v_hat_t) + eps)`

更新完成后，对每个独立参数张量计算：

`s_(t+1) = RMS(w_(t+1))`

参数单位是一个 weight/bias 张量，而非对每个标量取绝对值。初始化后，**包括 bias 在内都用自身 RMS**，不继续借用权重、不乘 λ、不平滑、不取比值、不加下限。若某张量更新后仍精确为零，下一步 s=0，可能永久冻结；保留该数学行为而不暗改算法。AMP 溢出整步跳过时，s 也不刷新。

动态模式和下一步 s 保存在 optimizer.state_dict；scales.jsonl 每 50 步采样各张量下一步的 s，relative_updates.jsonl 记录该步实际更新。动态版独立命名，不归入论文 Adam-S。
