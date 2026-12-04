"""Aggregate real run artifacts; never turn smoke tests or missing runs into evidence."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

try:
    from .prepare_wikitext103 import sha256
except ImportError:
    from prepare_wikitext103 import sha256

GRID = [("adam_lr5e-5", "adam", 5e-5), ("adam_lr1e-4", "adam", 1e-4),
        ("adam_s_lr2.5e-3", "adam_s", 2.5e-3), ("adam_s_lr5e-3", "adam_s", 5e-3),
        ("adam_s_dynamic_lr2.5e-3", "adam_s_dynamic", 2.5e-3),
        ("adam_s_dynamic_lr5e-3", "adam_s_dynamic", 5e-3)]


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def formal_protocol(config, optimizer, lr):
    a = config["args"]
    expected = dict(optimizer=optimizer, lr=lr, max_iters=3150, batch_size=32,
                    block_size=1024, warmup_iters=63, seed=1337, dtype="float16",
                    device="cuda", n_layer=12, n_head=12, n_embd=768, vocab_size=50257,
                    eval_interval=250, log_interval=10, update_interval=50, bias_scale=1.0)
    provenance = config.get("data_provenance") or {}
    return (all(a.get(k) == v for k, v in expected.items())
            and provenance.get("dataset") == "Salesforce/wikitext"
            and provenance.get("config") == "wikitext-103-raw-v1"
            and provenance.get("tokenizer") == "gpt2")


def test_report(directory, result):
    report = load(directory / "test_result.json")
    if not report or result.get("status") != "completed":
        return None
    ppl = report.get("test_ppl")
    if (report.get("training_result_sha256") != sha256(directory / "result.json")
            or report.get("step") != result.get("step") or report.get("checkpoint") != "final"
            or ppl is None or not math.isfinite(ppl)):
        return None
    return report


def matching_runs(runs, runs_dir):
    first = runs[0]
    for name, _, _, config, result in runs:
        if (config["data_sha256"] != first[3]["data_sha256"]
                or config["init_sha256"] != first[3]["init_sha256"]
                or result["data_order_sha256"] != first[4]["data_order_sha256"]):
            return False
        log = runs_dir / name / "relative_updates.jsonl"
        points = [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
        if {p["step"] for p in points if p.get("layers")} != set(range(50, 3151, 50)):
            return False
    return True


def analyze(runs_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Adam / Adam-S / 动态 Adam-S 实验报告", "",
             "验证集 ppl 来自完整 val.bin 的 token 加权平均交叉熵；比较最终步数的 ppl，最佳中间值仅供参考。",
             "正式协议：随机初始化，warmup=63（2%），weight decay=0，无梯度裁剪；实际超参见各 run/config.json。", "",
             "论文表 1 的目标是 test ppl：Adam @ 5e-5 = 22.20，固定 Adam-S @ 5e-3 = 18.78。",
             "3150 步、warmup、随机初始化等为实现假设；详见 paper_audit.md，不能把验证集阈值当作论文验收标准。",
             "动态版本为用户新增实验，不是论文方法。按最终 val ppl 选择各优化器的学习率；不使用 test 调参。", "",
             "| run | 优化器 | lr | 步数 | val ppl | test ppl | 最终 train loss | 耗时 (s) | 状态 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    available, valid, issues = [], [], []
    scales = None
    for name, optimizer, lr in GRID:
        directory = runs_dir / name
        cfg, result = load(directory / "config.json"), load(directory / "result.json")
        if not cfg or not result:
            lines.append(f"| {name} | {optimizer} | {lr:g} | — | — | — | — | — | 待运行 |")
            continue
        status = result["status"]
        formal = formal_protocol(cfg, optimizer, lr)
        ppl = (result.get("final_eval") or {}).get("val_ppl")
        train = result.get("train_loss")
        test = test_report(directory, result)
        lines.append(f"| {name} | {optimizer} | {cfg['args']['lr']:g} | {result.get('step', 0)} | "
                     f"{ppl if ppl is not None else '—'} | {test['test_ppl'] if test else '—'} | {train if train is not None else '—'} | "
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
            lines.append("尺度差异较小；仅凭此统计不能判定优化器优劣。")
        elif ratio < 10:
            lines.append("未达到旧任务说明的尺度比启发式阈值 10；该阈值不是论文判据。")
    else:
        lines.append("尚无初始化尺度数据。")
    lines += ["", "## 结论", ""]
    baseline = [v for v in valid if v[1] in ("adam", "adam_s")]
    if len(baseline) == 4:
        if matching_runs(baseline, runs_dir):
            selected = [min((v for v in baseline if v[1] == opt), key=lambda v: v[2])
                        for opt in ("adam", "adam_s")]
            lines.append(f"按验证集选择：{selected[0][0]} (val={selected[0][2]:.4f})，"
                         f"{selected[1][0]} (val={selected[1][2]:.4f})。")
            tests = [test_report(runs_dir / v[0], v[4]) for v in selected]
            if comparable_tests(tests):
                delta = tests[0]["test_ppl"] - tests[1]["test_ppl"]
                lines.append(f"所选配置 test ppl：Adam={tests[0]['test_ppl']:.4f}，"
                             f"Adam-S={tests[1]['test_ppl']:.4f}，Adam−Adam-S={delta:.4f}；"
                             "正值表示固定 Adam-S 更低。单 seed 不构成统计显著性结论。")
            else:
                lines.append("缺少有效且一致的 test 评估，暂不能判断论文的 test ppl 效果。")
        else:
            lines.append("初始化、数据顺序、相对更新测量或尺度验收未通过，暂不能作公平对照结论。")
    else:
        lines.append(f"原始对照尚未完成（合格完成 {len(baseline)}/4）。不能判断 Adam-S 是否有优势。")
    lines += ["", "## 论文原始学习率对照", "",
              "| 配置 | 论文 test ppl | 本次 test ppl |", "| --- | --- | --- |"]
    for name, reference in (("adam_lr5e-5", 22.20), ("adam_s_lr5e-3", 18.78)):
        found = next((v for v in baseline if v[0] == name), None)
        test = test_report(runs_dir / name, found[4]) if found else None
        lines.append(f"| {name} | {reference:.2f} | {test['test_ppl'] if test else '待评估'} |")
    dynamic = [v for v in valid if v[1] == "adam_s_dynamic"]
    lines += ["", "## 动态尺度扩展", "",
              "s₀ 使用初始化尺度；每次实际更新后 sₜ₊₁=RMS(wₜ₊₁)，包含 bias 自身 RMS。AMP 跳步不刷新。",
              "每 50 步的 scales.jsonl 记录供下一步使用的各张量尺度；精确为零的动态 RMS 不设下限，可能冻结该张量。"]
    if len(valid) == len(GRID) and matching_runs(valid, runs_dir):
        chosen = [min((v for v in valid if v[1] == opt), key=lambda v: v[2])
                  for opt in ("adam", "adam_s", "adam_s_dynamic")]
        tests = [test_report(runs_dir / v[0], v[4]) for v in chosen]
        if comparable_tests(tests):
            lines += [f"按 val 选取 {v[0]}：test ppl={t['test_ppl']:.4f}。" for v, t in zip(chosen, tests)]
        else:
            lines.append("六组训练齐全，仍缺少有效且一致的测试集评估。")
    else:
        lines.append(f"动态组完成 {len(dynamic)}/2；六组公平对照尚未就绪。")
    for name, optimizer, ppl, _, result in valid:
        if result.get("skipped_steps"):
            lines.append(f"{name}：GradScaler 跳过 {result['skipped_steps']} 次更新，需结合日志审视。")
    if issues:
        lines += ["", "运行错误："] + [f"- {issue}" for issue in issues]
    plot_updates(available, out / "rel_update.png")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def comparable_tests(reports):
    if not all(reports):
        return False
    first_hash = reports[0].get("test_sha256")
    return bool(first_hash) and all(r.get("test_sha256") == first_hash
        and (r.get("data_provenance") or {}).get("config") == "wikitext-103-raw-v1"
        and (r.get("data_provenance") or {}).get("dataset") == "Salesforce/wikitext"
        and (r.get("data_provenance") or {}).get("tokenizer") == "gpt2" for r in reports)


def plot_updates(available, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(14, 13), sharey=True)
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
