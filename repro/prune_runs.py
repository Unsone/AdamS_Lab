"""Delete named training artifacts only, retaining results and dataset files.

Dry-run by default. Paths must be recognized experiment/export directories
inside the explicit project root. Never follows symlinks or removes folders.
"""
import argparse
import json
import os
from pathlib import Path

WEIGHTS = ("checkpoint.pt", "best_model.pt", "checkpoint.tmp", "best_model.tmp")
DETAILS = ("tensor_stats.jsonl", "relative_updates.jsonl", "scales.jsonl")
TERMINAL = {"completed", "failed", "diverged"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def checked(path, project, boundary):
    path, project, boundary = Path(path), Path(project).resolve(), Path(boundary).resolve()
    resolved = path.resolve()
    linked = any(p.is_symlink() for p in (path, *path.parents) if p != project and project in p.parents)
    if (linked or not resolved.is_relative_to(project) or not resolved.is_relative_to(boundary)
            or resolved.is_relative_to(project / "data") or resolved == project):
        raise ValueError(f"unsafe cleanup path: {path}")
    return resolved


def active_outputs(project):
    """On Linux also catch completed training whose test process is still live."""
    paths = []
    if os.name != "posix" or not Path("/proc").exists():
        return paths
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if not any(Path(arg).name in ("train.py", "evaluate_test.py", "run_search.py") for arg in args):
                continue
            cwd = (entry / "cwd").resolve()
            for flag in ("--out_dir", "--run_dir", "--runs_dir"):
                if flag in args:
                    path = Path(args[args.index(flag) + 1])
                    paths.append((cwd / path).resolve() if not path.is_absolute() else path.resolve())
        except (OSError, ValueError, IndexError):
            continue  # Process can disappear between /proc reads.
    return paths


def plan_cleanup(project, run_dirs, export_dirs=()):
    project = Path(project).resolve()
    plan, skipped = [], []
    active = active_outputs(project)
    for name in run_dirs:
        root = checked(project / name, project, project)
        if root == project or root.is_relative_to(project / ".git") or root.is_relative_to(project / "repro"):
            raise ValueError(f"not an experiment directory: {root}")
        if not root.exists():
            continue
        if any(p.is_relative_to(root) or root.is_relative_to(p) for p in active):
            raise ValueError(f"active training/search/test process uses {root}; stop it before cleanup")
        state = load(root / "search_status.json")
        if state and state.get("status") == "running":
            raise ValueError(f"search_status still running: {root}")
        configs = list(root.rglob("config.json"))
        if not configs:
            raise ValueError(f"no recognized training configs under {root}")
        for config in configs:
            run = checked(config.parent, project, root)
            cfg, result = load(config), load(run / "result.json")
            if not cfg or "model" not in cfg or "args" not in cfg:
                continue
            if not result or result.get("status") not in TERMINAL:
                skipped.append(str(run))
                continue
            for filename in WEIGHTS + DETAILS:
                path = checked(run / filename, project, root)
                if path.is_file():
                    plan.append(dict(path=str(path), bytes=path.stat().st_size))
    for name in export_dirs:
        root = checked(project / name, project, project)
        if not root.exists():
            continue
        recognized = []
        for manifest_path in root.rglob("manifest.json"):
            directory = checked(manifest_path.parent, project, root)
            manifest = load(manifest_path)
            if manifest and "csv" in manifest and "runs" in manifest:
                recognized.append(directory)
        if not recognized:
            raise ValueError(f"not a recognized diagnostics export: {root}")
        for directory in recognized:
            for filename in ("parameter_steps.csv.gz", "training_diagnostics.tar.gz"):
                path = checked(directory / filename, project, root)
                if path.is_file():
                    plan.append(dict(path=str(path), bytes=path.stat().st_size))
    unique = {entry["path"]: entry for entry in plan}
    return dict(files=list(unique.values()), skipped_incomplete=skipped,
                bytes=sum(entry["bytes"] for entry in unique.values()))


def apply_cleanup(project, plan):
    project = Path(project).resolve()
    removed = []
    # Revalidate all targets before any deletion; no recursive deletes.
    for entry in plan["files"]:
        checked(entry["path"], project, project)
    for entry in plan["files"]:
        Path(entry["path"]).unlink()
        removed.append(entry)
    report = dict(deleted=removed, bytes_freed=sum(p["bytes"] for p in removed),
                  skipped_incomplete=plan["skipped_incomplete"])
    (project / "cleanup_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def discard_completed_weights(directory, keep_best):
    """Compact storage for a single job owned by the current search runner."""
    directory = Path(directory).resolve()
    result = load(directory / "result.json")
    if not result or result.get("status") != "completed":
        return
    removed = []
    for name in WEIGHTS:
        if keep_best and name == "best_model.pt":
            continue
        path = checked(directory / name, directory, directory)
        if path.is_file():
            removed.append(dict(name=name, bytes=path.stat().st_size))
            path.unlink()
    if removed:
        (directory / "storage_cleanup.json").write_text(json.dumps(
            dict(deleted=removed, keep_best=keep_best, training_completed=True), indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--run_dirs", nargs="+", default=["runs", "runs_traced", "runs_overnight"])
    ap.add_argument("--export_dirs", nargs="*", default=[])
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    plan = plan_cleanup(args.project_root, args.run_dirs, args.export_dirs)
    print(json.dumps(plan, indent=2))
    print(f"{'Deleting' if args.apply else 'Dry run; would free'} {plan['bytes'] / 1024**3:.3f} GiB")
    if args.apply:
        print(json.dumps(apply_cleanup(args.project_root, plan), indent=2))
