# Adam / Adam-S / 动态 Adam-S 实验报告

验证集 ppl 来自完整 val.bin 的 token 加权平均交叉熵；比较最终步数的 ppl，最佳中间值仅供参考。
正式协议：随机初始化，warmup=63（2%），weight decay=0，无梯度裁剪；实际超参见各 run/config.json。

论文表 1 的目标是 test ppl：Adam @ 5e-5 = 22.20，固定 Adam-S @ 5e-3 = 18.78。
3150 步、warmup、随机初始化等为实现假设；详见 paper_audit.md，不能把验证集阈值当作论文验收标准。
动态版本为用户新增实验，不是论文方法。按最终 val ppl 选择各优化器的学习率；不使用 test 调参。

| run | 优化器 | lr | 步数 | val ppl | test ppl | 最终 train loss | 耗时 (s) | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adam_lr5e-5 | adam | 5e-05 | — | — | — | — | — | 待运行 |
| adam_lr1e-4 | adam | 0.0001 | — | — | — | — | — | 待运行 |
| adam_s_lr2.5e-3 | adam_s | 0.0025 | — | — | — | — | — | 待运行 |
| adam_s_lr5e-3 | adam_s | 0.005 | — | — | — | — | — | 待运行 |
| adam_s_dynamic_lr2.5e-3 | adam_s_dynamic | 0.0025 | — | — | — | — | — | 待运行 |
| adam_s_dynamic_lr5e-3 | adam_s_dynamic | 0.005 | — | — | — | — | — | 待运行 |

## 初始化尺度

148 个独立参数张量；有效 s：min=0.0040732864，median=0.02000122，max=1，max/min=245.5020。
零初始化 bias/LayerNorm β 继承同模块 weight 的尺度；raw_rms 与继承来源见 s_table.csv。
本表为 inspect_init.py 在 CPU 上生成的初始化检查，不代表已经训练。

## 结论

原始对照尚未完成（合格完成 0/4）。不能判断 Adam-S 是否有优势。

## 论文原始学习率对照

| 配置 | 论文 test ppl | 本次 test ppl |
| --- | --- | --- |
| adam_lr5e-5 | 22.20 | 待评估 |
| adam_s_lr5e-3 | 18.78 | 待评估 |

## 动态尺度扩展

s₀ 使用初始化尺度；每次实际更新后 sₜ₊₁=RMS(wₜ₊₁)，包含 bias 自身 RMS。AMP 跳步不刷新。
每 50 步的 scales.jsonl 记录供下一步使用的各张量尺度；精确为零的动态 RMS 不设下限，可能冻结该张量。
动态组完成 0/2；六组公平对照尚未就绪。
