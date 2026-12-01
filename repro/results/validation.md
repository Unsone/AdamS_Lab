# 本地验证记录

- 环境：Windows，Python 3.11.15，PyTorch 2.13.0+cpu；无可用 CUDA。
- `python -m unittest discover -s repro -p 'test_*.py' -v`：11 项通过。
- 两种优化器各自完成合成数据小模型训练，并验证模拟中断后续训与连续运行的所有模型张量逐位一致；两种优化器的数据顺序散列一致。
- GPT-2 small 初始化：124,439,808 个独立参数，148 个独立参数张量；权重绑定已验证。
- 完整初始化尺度 min=0.0040732864，median=0.0200012196，max=1，max/min=245.5020；详见 s_table.csv。
- Git Bash 的 `bash -n repro/run_grid.sh` 通过。
- 四组 CPU 合成小模型 CLI 运行均完成，数据顺序散列相同；汇总与相对更新绘图输出已检查，报告正确标注为非正式设置。
- 当前尚未在 Linux / PyTorch 2.6.0+cu124 / V100 上验证显存、吞吐或完整训练。
- 尚未下载完整 WikiText-103 或跑四组正式训练，尚无正式 val ppl。summary.md 的待运行行与图中的无测量标记不代表实验结果。
