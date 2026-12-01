# Adam / Adam-S 实验报告

验证集 ppl 来自完整 val.bin 的 token 加权平均交叉熵；比较最终步数的 ppl，最佳中间值仅供参考。
正式协议：随机初始化，warmup=63（2%），weight decay=0，无梯度裁剪；实际超参见各 run/config.json。

| run | 优化器 | lr | 步数 | val ppl | 最终 train loss | 耗时 (s) | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adam_lr5e-5 | adam | 5e-05 | — | — | — | — | 待运行 |
| adam_lr1e-4 | adam | 0.0001 | — | — | — | — | 待运行 |
| adam_s_lr2.5e-3 | adam_s | 0.0025 | — | — | — | — | 待运行 |
| adam_s_lr5e-3 | adam_s | 0.005 | — | — | — | — | 待运行 |

## 初始化尺度

148 个独立参数张量；有效 s：min=0.0040732864，median=0.02000122，max=1，max/min=245.5020。
零初始化 bias/LayerNorm β 继承同模块 weight 的尺度；raw_rms 与继承来源见 s_table.csv。
本表为 inspect_init.py 在 CPU 上生成的初始化检查，不代表已经训练。

## 结论

正式四组对照尚未完成（合格完成 0/4）。不能判断 Adam-S 是否有优势。
