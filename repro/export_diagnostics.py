"""Export available diagnostics without fabricating unrecorded history."""
import argparse
import csv
import gzip
import io
import json
import tarfile
from pathlib import Path

try:
    from .diagnostics import select_names
except ImportError:
    from diagnostics import select_names


FIELDS = ["run", "step", "parameter", "numel", "lr", "skipped", "weight_norm_before",
          "weight_norm_after", "weight_rms_before", "weight_rms_after", "has_grad",
          "grad_norm", "grad_rms", "grad_finite", "update_norm", "relative_update", "scale_used", "scale_next",
          "record_source"]


def entries(path):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def export(runs_dir, out_dir, results_dir=None, tensor_count=16, tensor_seed=2026):
    runs_dir, out_dir = Path(runs_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "parameter_steps.csv.gz"
    counts = {}
    with gzip.open(csv_path, "wt", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for run in sorted(runs_dir.iterdir()):
            if not run.is_dir() or not (run / "config.json").exists():
                continue
            selection_path = run / "tensor_selection.json"
            if selection_path.exists():
                names = json.loads(selection_path.read_text())["names"]
            else:
                with (run / "s_table.csv").open(encoding="utf-8") as table:
                    names = [r["name"] for r in csv.DictReader(table)]
            selected = set(select_names(names, tensor_count, tensor_seed))
            count, dense_steps = 0, set()
            for record in entries(run / "tensor_stats.jsonl"):
                dense_steps.add(record["step"])
                for name, stats in record["tensors"].items():
                    if name not in selected:
                        continue
                    writer.writerow(dict(run=run.name, step=record["step"], parameter=name,
                        lr=record["lr"], skipped=record["skipped"], record_source="tensor_stats", **stats))
                    count += 1
            # Legacy measurements describe one actual sampled update, NOT an
            # accumulated 50-step update. Missing fields remain empty in CSV.
            for record in entries(run / "relative_updates.jsonl"):
                if record["step"] in dense_steps:
                    continue
                for name, relative in record["tensors"].items():
                    if name not in selected:
                        continue
                    writer.writerow(dict(run=run.name, step=record["step"], parameter=name,
                        skipped=record["skipped"], relative_update=relative,
                        record_source="legacy_relative_only"))
                    count += 1
            counts[run.name] = dict(rows=count, full_stat_steps=len(dense_steps), selected_names=sorted(selected))
    manifest = dict(runs=counts, csv=csv_path.name, selection_seed=tensor_seed,
        selection_count_requested=tensor_count,
        note="Empty CSV fields were not recorded; legacy rows only contain sampled relative updates. "
             "Grad_norm is unscaled minibatch gradient L2 norm, not a full gradient array. "
             "No intermediate weight/gradient tensors can be recovered from these scalar logs.")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive = out_dir / "training_diagnostics.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(csv_path, arcname=csv_path.name)
        bundle.add(out_dir / "manifest.json", arcname="manifest.json")
        for run in sorted(runs_dir.iterdir()):
            if not run.is_dir() or not (run / "config.json").exists():
                continue
            for path in sorted(run.iterdir()):
                if path.name in ("config.json", "result.json", "test_result.json", "test_best_result.json", "metrics.jsonl", "tensor_selection.json", "s_table.csv", "storage_cleanup.json"):
                    bundle.add(path, arcname=f"runs/{run.name}/{path.name}")
            selected = set(counts[run.name]["selected_names"])
            scale_records = [dict(record, tensors={n: s for n, s in record["tensors"].items() if n in selected})
                             for record in entries(run / "scales.jsonl")]
            if scale_records:
                payload = "".join(json.dumps(r) + "\n" for r in scale_records).encode("utf-8")
                info = tarfile.TarInfo(f"runs/{run.name}/selected_scales.jsonl")
                info.size = len(payload)
                bundle.addfile(info, io.BytesIO(payload))
        if results_dir:
            for path in sorted(Path(results_dir).iterdir()):
                if path.is_file() and path.suffix in (".md", ".png", ".csv", ".json"):
                    bundle.add(path, arcname=f"results/{path.name}")
    print(json.dumps(manifest, indent=2))
    print("Download:", archive)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", type=Path, default=Path("runs"))
    ap.add_argument("--out_dir", type=Path, default=Path("exports"))
    ap.add_argument("--results_dir", type=Path)
    ap.add_argument("--tensor_count", type=int, default=16, help="0 exports all recorded tensors")
    ap.add_argument("--tensor_seed", type=int, default=2026)
    args = ap.parse_args()
    if args.tensor_count < 0:
        ap.error("tensor_count must be nonnegative")
    export(args.runs_dir, args.out_dir, args.results_dir, args.tensor_count, args.tensor_seed)
