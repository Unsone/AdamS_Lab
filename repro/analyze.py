"""Aggregate real run artifacts; never turn smoke tests or missing runs into evidence."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

GRID = [("adam_lr5e-5", "adam", 5e-5), ("adam_lr1e-4", "adam", 1e-4),
        ("adam_s_lr2.5e-3", "adam_s", 2.5e-3), ("adam_s_lr5e-3", "adam_s", 5e-3)]


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def formal_protocol(config, optimizer, lr):
    a = config["args"]
    expected = dict(optimizer=optimizer, lr=lr, max_iters=3150, batch_size=32,
                    block_size=1024, warmup_iters=63, seed=1337, dtype="float16",
                    device="cuda", n_layer=12, n_head=12, n_embd=768, vocab_size=50257,
                    eval_interval=250, log_interval=10, update_interval=50)
    provenance = config.get("data_provenance") or {}
    return (all(a.get(k) == v for k, v in expected.items())
            and provenance.get("dataset") == "Salesforce/wikitext"
            and provenance.get("config") == "wikitext-103-raw-v1"
            and provenance.get("tokenizer") == "gpt2")


def analyze(runs_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Adam / Adam-S 实验报告", "",
             "验证集 ppl 来自完整 val.bin 的 token 加权平均交叉熵；比较最终步数的 ppl，最佳中间值仅供参考。",
             "正式协议：随机初始化，warmup=63（2%），weight decay=0，无梯度裁剪；实际超参见各 run/config.json。", "",
             "| run | 优化器 | lr | 步数 | val ppl | 最终 train loss | 耗时 (s) | 状态 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    available, valid, issues = [], [], []
    scales = None
    for name, optimizer, lr in GRID:
        directory = runs_dir / name
        cfg, result = load(directory / "config.json"), load(directory / "result.json")
        if not cfg or not result:
            lines.append(f"| {name} | {optimizer} | {lr:g} | — | — | — | — | 待运行 |")
            continue
        status = result["status"]
        formal = formal_protocol(cfg, optimizer, lr)
        ppl = (result.get("final_eval") or {}).get("val_ppl")
        train = result.get("train_loss")
        lines.append(f"| {name} | {optimizer} | {cfg['args']['lr']:g} | {result.get('step', 0)} | "
                     f"{ppl if ppl is not None else '—'} | {train if train is not None else '—'} | "
                     f"{result.get('elapsed_seconds', '—')} | {status}{'' if formal else ' / 非正式设置'} |")
        available.append((name, directory, cfg, result))
        if formal and status == "completed" and result.get("step") == 3150 and ppl is not None:
            valid.append((name, optimizer, ppl, cfg, result))
        if result.get("error"):
            issues.append(f"{name}: {result['error']}")
        if formal and (directory / "s_table.csv").exists() and scales is None:
            scales = (directory / "s_table.csv").read_text(encoding="utf-8")
    if scales:
        (out / "s_table.csv").write_text(scales, encoding="utf-8")
    scale_path = out / "s_table.csv"
    ratio = None
    lines += ["", "## 初始化尺度", ""]
    if scale_path.exists():
        with scale_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        values = [float(r["s"]) for r in rows]
        ratio = max(values) / min(values)
        lines.append(f"{len(values)} 个独立参数张量；有效 s：min={min(values):.8g}，"
                     f"median={statistics.median(values):.8g}，max={max(values):.8g}，max/min={ratio:.4f}。")
        lines.append("零初始化 bias/LayerNorm β 继承同模块 weight 的尺度；raw_rms 与继承来源见 s_table.csv。")
        if not scales:
            lines.append("本表为 inspect_init.py 在 CPU 上生成的初始化检查，不代表已经训练。")
        if ratio < 3:
            lines.append("Adam-S 在本模型上无校正空间。")
        elif ratio < 10:
            lines.append("尺度分布未达到规格的 max/min ≥ 10 验收标准。")
    else:
        lines.append("尚无初始化尺度数据。")
    lines += ["", "## 结论", ""]
    if len(valid) == 4:
        identical = all(v[3]["data_sha256"] == valid[0][3]["data_sha256"]
                        and v[3]["init_sha256"] == valid[0][3]["init_sha256"]
                        and v[4]["data_order_sha256"] == valid[0][4]["data_order_sha256"] for v in valid)
        measured = True
        for name, _, _, _, _ in valid:
            log = runs_dir / name / "relative_updates.jsonl"
            points = [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
            expected_steps = set(range(50, 3151, 50))
            measured &= {p["step"] for p in points if p.get("layers")} == expected_steps
        if identical and measured and ratio is not None and ratio >= 10:
            adam = min(v[2] for v in valid if v[1] == "adam")
            adam_s = min(v[2] for v in valid if v[1] == "adam_s")
            delta = adam - adam_s
            if delta > .5:
                verdict = "按任务的差值判据，Adam-S 在本设置下优势成立"
            elif delta >= -.5:
                verdict = "未复现出优势（差距在 ±0.5 内）"
            else:
                verdict = "Adam 最优值更好；需检查初始化与学习率设置后再解释"
            lines.append(f"{verdict}。最优最终 val ppl：Adam={adam:.4f}，Adam-S={adam_s:.4f}，差={delta:.4f}。")
            lines.append("四组使用同一 seed，以上为该设置的观察，不能替代多 seed 显著性检验。")
        else:
            lines.append("初始化、数据顺序、相对更新测量或尺度验收未通过，暂不能作公平对照结论。")
    else:
        lines.append(f"正式四组对照尚未完成（合格完成 {len(valid)}/4）。不能判断 Adam-S 是否有优势。")
    for name, optimizer, ppl, _, result in valid:
        if optimizer == "adam" and name == "adam_lr5e-5" and not 20 <= ppl <= 26:
            lines.append(f"基线 val ppl={ppl:.4f} 未落在任务预期 20–26；这只是排查信号，不是代码正确性的充分判据。")
        if result.get("skipped_steps"):
            lines.append(f"{name}：GradScaler 跳过 {result['skipped_steps']} 次更新，需结合日志审视。")
    if issues:
        lines += ["", "运行错误："] + [f"- {issue}" for issue in issues]
    plot_updates(available, out / "rel_update.png")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_updates(available, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    for ax, (name, _, _) in zip(axes.flat, GRID):
        found = next((v for v in available if v[0] == name), None)
        log = found[1] / "relative_updates.jsonl" if found else None
        points = [json.loads(s) for s in log.read_text().splitlines()] if log and log.exists() else []
        keys = sorted({k for p in points for k in p["layers"]})
        for key in keys:
            pairs = [(p["step"], p["layers"].get(key)) for p in points]
            pairs = [(x, y) for x, y in pairs if y is not None and math.isfinite(y) and y > 0]
            if pairs:
                ax.plot(*zip(*pairs), label=key, linewidth=1)
        ax.set_title(name + (" [SMOKE / NON-PROTOCOL]" if found and not formal_protocol(found[2],
                     next(g[1] for g in GRID if g[0] == name), next(g[2] for g in GRID if g[0] == name)) else ""))
        ax.set_xlabel("Training step")
        ax.set_ylabel("||actual delta W|| / ||W before step||")
        ax.set_yscale("log")
        ax.grid(alpha=.2)
        if keys:
            ax.legend(fontsize=6, ncol=3)
        else:
            ax.text(.5, .5, "No training measurements", ha="center", transform=ax.transAxes)
    fig.suptitle("Per-layer relative updates (sum of squared tensor norms per layer)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", type=Path, default=Path("runs"))
    ap.add_argument("--out_dir", type=Path, default=Path("repro/results"))
    args = ap.parse_args()
    analyze(args.runs_dir, args.out_dir)
