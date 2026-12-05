"""Report staged searches separately from the historical six-run experiment."""
import csv
import json
import math
from pathlib import Path

try:
    from .run_search import OPTIMIZERS, eligible, file_hash, read_json
except ImportError:
    from run_search import OPTIMIZERS, eligible, file_hash, read_json


def select_finalists(root):
    jobs = read_json(root / "long_jobs.json") or []
    selected, signatures = [], []
    for optimizer in OPTIMIZERS:
        candidates = [(job, eligible(job, root)) for job in jobs if job["optimizer"] == optimizer]
        completed = [(job, result) for job, result in candidates if result is not None]
        if not completed:
            raise RuntimeError(f"{optimizer}: no completed long-budget run")
        job, result = min(completed, key=lambda pair: (pair[1]["best_eval"]["val_ppl"], pair[0]["lr"]))
        selected.append(job)
        for candidate, completed_result in completed:
            config = read_json(root / "long" / candidate["name"] / "config.json")
            signatures.append((config["init_sha256"], config["data_sha256"], completed_result["data_order_sha256"],
                               candidate["steps"]))
    if any(signature != signatures[0] for signature in signatures):
        raise RuntimeError("long-run initialization, data, order or training budget differs")
    return selected


def valid_best_test(directory, result):
    test = read_json(directory / "test_best_result.json")
    if (not test or result.get("status") != "completed" or test.get("checkpoint") != "best"
            or test.get("training_result_sha256") != file_hash(directory / "result.json")
            or test.get("training_step") != result.get("step")
            or test.get("step") != result.get("best_eval", {}).get("step")
            or test.get("test_ppl") is None):
        return None
    return test


def create_report(root):
    manifest = read_json(root / "manifest.json")
    if not manifest:
        return
    report_dir = root / "report"
    report_dir.mkdir(exist_ok=True)
    settings = manifest["settings"]
    jobs = manifest["screen_jobs"] + (read_json(root / "long_jobs.json") or [])
    lines = ["# 分阶段学习率搜索与较长训练", "",
             f"短搜索：每种优化器 {len(settings['adam_lrs'])} 档学习率，每档 {settings['screen_iters']} 步。",
             f"长训练：每种按短搜索 best val 选前 {settings['top_k']} 档，全部从同一初始化重新训练 {settings['long_iters']} 步。",
             "每次 warmup=总步数的 2%（默认），cosine 周期与该次总步数一致，最低为峰值 10%。具体值见 manifest.json。",
             "长训练在相同预算下记录最终 val 和最佳 val；先按最佳 val 选择 lr/checkpoint，再只评估三种方法的所选模型 test ppl。",
             "学习率搜索和训练预算均有限，所选配置只是本次范围内的最佳观测，不代表全局最优或已经收敛。单 seed 无统计显著性保证。", ""]
    if settings.get("storage_policy") == "compact":
        lines += ["节省存储：已完成搜索不保留模型；长训练仅保留 best_model.pt 与抽样统计。完整训练断点在任务完成后自动释放。", ""]
    if settings["tiny"] or settings["device"] != "cuda":
        lines += ["**合成小模型/CPU 流程检查，不能作为正式语言建模实验结果。**", ""]
    lines += ["| 阶段 | run | lr | 状态 | 完成步数 | 最终 val ppl | 最佳 val ppl | 最佳步数 | 训练耗时(s) | AMP跳步 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows = []
    for job in jobs:
        directory = root / job["stage"] / job["name"]
        result = read_json(directory / "result.json") or {}
        final, best = result.get("final_eval", {}), result.get("best_eval", {})
        row = dict(stage=job["stage"], run=job["name"], optimizer=job["optimizer"], lr=job["lr"],
                   status=result.get("status", "pending"), step=result.get("step", 0),
                   final_val_ppl=final.get("val_ppl"), best_val_ppl=best.get("val_ppl"),
                   best_step=best.get("step"), seconds=result.get("elapsed_seconds"), skipped=result.get("skipped_steps"))
        rows.append(row)
        lines.append("| " + " | ".join(str(row[key]) if row[key] is not None else "—" for key in
            ("stage", "run", "lr", "status", "step", "final_val_ppl", "best_val_ppl", "best_step", "seconds", "skipped")) + " |")
    with (report_dir / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines += ["", "## 搜索范围与训练末期检查", ""]
    for optimizer in OPTIMIZERS:
        candidates = [r for r in rows if r["stage"] == "screen" and r["optimizer"] == optimizer
                      and r["status"] == "completed" and r["best_val_ppl"] is not None]
        if candidates:
            winner = min(candidates, key=lambda r: r["best_val_ppl"])
            lrs = settings["adam_lrs"] if optimizer == "adam" else settings["scaled_lrs"]
            boundary = "；最佳点位于搜索边界，范围可能仍不足" if winner["lr"] in (min(lrs), max(lrs)) else ""
            lines.append(f"- {optimizer} 短搜索最优 lr={winner['lr']:g}{boundary}。")
    for row in rows:
        if row["stage"] != "long" or row["status"] != "completed":
            continue
        log = root / "long" / row["run"] / "metrics.jsonl"
        points = [json.loads(s) for s in log.read_text().splitlines() if s.strip()]
        points = [(p["step"], p["val_loss"]) for p in points if "val_loss" in p]
        tail = points[-3:]
        decreasing = len(tail) >= 2 and all(b[1] < a[1] for a, b in zip(tail, tail[1:]))
        lines.append(f"- {row['run']}：最后三次 val loss={tail}；"
                     + ("末期仍在下降，训练预算可能不足。" if decreasing else "需结合曲线判断平台或波动，不能仅凭步数宣称收敛。"))
        if row["best_step"] >= .8 * settings["long_iters"]:
            lines.append("  最佳验证点位于训练末尾 20%，仍可能受训练预算限制。")
    lines += ["", "## 长训练选定配置及测试", ""]
    selected = read_json(root / "selected_long.json") or []
    tests = []
    for job in selected:
        directory = root / "long" / job["name"]
        result = read_json(directory / "result.json") or {}
        test = valid_best_test(directory, result)
        if test:
            tests.append(test)
        lines.append(f"- {job['optimizer']}：lr={job['lr']:g}，best val={result.get('best_val_ppl')}，"
                     f"最佳步数={result.get('best_eval', {}).get('step')}，test ppl={test['test_ppl'] if test else '待评估'}。")
    if not selected:
        lines.append("尚未完成长预算配置选择。短训练结果不能替代长训练比较。")
    if len(tests) == len(OPTIMIZERS):
        if len({t["test_sha256"] for t in tests}) != 1:
            lines.append("测试集指纹不一致，不能作对照结论。")
        else:
            lines.append("三种方法的所选模型已在同一测试集上评估；排名仅适用于当前搜索、预算和 seed。")
    lines += ["", "诊断：长训练 tensor_stats.jsonl 记录每一步的固定随机张量子集；名单见 tensor_selection.json。",
              "论文训练时长、初始化等仍存在未公开细节，不能以此保证精确复现其绝对 ppl。"]
    (report_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_search(root, manifest, jobs, report_dir)


def plot_search(root, manifest, jobs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    for i, optimizer in enumerate(OPTIMIZERS):
        for j, stage in enumerate(("screen", "long")):
            ax = axes[i, j]
            for job in jobs:
                if job["optimizer"] != optimizer or job["stage"] != stage:
                    continue
                path = root / stage / job["name"] / "metrics.jsonl"
                points = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
                points = [(p["step"], p["val_ppl"]) for p in points
                          if p.get("val_ppl") is not None and math.isfinite(p["val_ppl"])]
                if points:
                    ax.plot(*zip(*points), label=f"lr={job['lr']:g}")
            ax.set_title(f"{optimizer} / {stage}")
            ax.set_xlabel("Training step")
            ax.set_ylabel("Validation perplexity")
            ax.set_yscale("log")
            ax.grid(alpha=.2)
            if ax.lines:
                ax.legend(fontsize=8)
    fig.suptitle("Validation learning curves" + (" [SYNTHETIC SMOKE TEST]" if manifest["settings"]["tiny"] else ""))
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=130)
    plt.close(fig)
