"""Two-GPU staged learning-rate search; validation selects, test only follows.

Refined default: 36 x 6300-step search runs, then 6 fresh x 9450-step long runs.
Every optimizer receives the same candidate count, top-k and training budgets.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import signal
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parent.parent
OPTIMIZERS = ("adam", "adam_s", "adam_s_dynamic")
PRESETS = {
    "economy": dict(out_dir="runs_economy", screen_iters=6300, long_iters=9450,
        adam_lrs="2e-4,3e-4,4e-4,5e-4,6e-4,8e-4",
        scaled_lrs="0.02,0.03,0.035,0.04,0.05,0.06", storage_policy="compact"),
    "coarse": dict(out_dir="runs_overnight", screen_iters=3150, long_iters=6300,
        adam_lrs="5e-5,1e-4,2e-4,4e-4,8e-4,1.6e-3", scaled_lrs="2.5e-3,5e-3,1e-2,2e-2,4e-2,8e-2",
        storage_policy="keep"),
    "refined": dict(out_dir="runs_refined", screen_iters=6300, long_iters=9450,
        adam_lrs="1e-4,1.5e-4,2e-4,2.5e-4,3e-4,4e-4,5e-4,6e-4,7e-4,8e-4,1e-3,1.2e-3",
        scaled_lrs="1e-2,1.5e-2,2e-2,2.5e-2,3e-2,3.5e-2,4e-2,4.5e-2,5e-2,5.5e-2,6e-2,7e-2",
        storage_policy="compact"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def screen_jobs(adam_lrs, scaled_lrs, steps):
    jobs = []
    for i in range(len(adam_lrs)):
        for optimizer in OPTIMIZERS:
            lr = adam_lrs[i] if optimizer == "adam" else scaled_lrs[i]
            jobs.append(dict(name=f"{optimizer}_lr{lr:g}", optimizer=optimizer, lr=lr,
                             steps=steps, stage="screen"))
    return jobs


def eligible(job, root):
    result = read_json(root / job["stage"] / job["name"] / "result.json")
    if (result and result.get("status") == "completed" and result.get("step") == job["steps"]
            and result.get("best_eval", {}).get("val_ppl") is not None):
        return result
    return None


def choose_long_jobs(jobs, root, top_k, long_steps):
    selected = []
    for optimizer in OPTIMIZERS:
        candidates = [(job, eligible(job, root)) for job in jobs if job["optimizer"] == optimizer]
        candidates = [(job, result) for job, result in candidates if result is not None]
        if len(candidates) < top_k:
            raise RuntimeError(f"{optimizer} has fewer than {top_k} completed screening candidates")
        candidates.sort(key=lambda pair: (pair[1]["best_eval"]["val_ppl"], pair[0]["lr"]))
        selected.extend(dict(job, stage="long", steps=long_steps) for job, _ in candidates[:top_k])
    return selected


def training_command(args, job):
    warmup = min(job["steps"] - 1, max(1, round(job["steps"] * args.warmup_fraction)))
    directory = args.out_dir / job["stage"] / job["name"]
    command = [args.python, "-u", str(ROOT / "repro/train.py"),
               "--data_dir", str(args.data_dir), "--out_dir", str(directory),
               "--optimizer", job["optimizer"], "--lr", str(job["lr"]),
               "--max_iters", str(job["steps"]), "--warmup_iters", str(warmup),
               "--eval_interval", str(args.eval_interval), "--seed", str(args.seed),
               "--tensor_stats_interval", str(args.stats_interval if job["stage"] == "long" else 0),
               "--tensor_stats_count", str(args.stats_count), "--tensor_stats_seed", str(args.stats_seed),
               "--device", args.device, "--dtype", "float16" if args.device == "cuda" else "float32"]
    if args.tiny:
        command += ["--n_layer", "1", "--n_head", "2", "--n_embd", "16", "--vocab_size", "31",
                    "--batch_size", "2", "--block_size", "8", "--loss_chunk_size", "5", "--update_interval", "2"]
    compact = getattr(args, "storage_policy", "keep") == "compact"
    if compact and job["stage"] == "screen":
        command.append("--no_best_model")
    command += ["--min_free_gb", str(getattr(args, "min_free_gb", 0))]
    if args.resume and (directory / "checkpoint.pt").exists():
        command.append("--resume")
    return command


class Workers:
    def __init__(self, args):
        self.args = args
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.children = set()
        self.interrupted = False
        self.gpu_pool = None
        if args.gpus == ["auto"]:
            try:
                from .gpu_pool import GpuPool
            except ImportError:
                from gpu_pool import GpuPool
            self.gpu_pool = GpuPool(args.out_dir / "gpu_wait_status.json",
                min_free_gb=args.gpu_min_free_gb, max_util=args.gpu_max_util,
                idle_seconds=args.gpu_idle_seconds, poll_seconds=args.gpu_poll_seconds)

    def acquire_gpu(self, fixed_gpu):
        if self.gpu_pool is None:
            return fixed_gpu
        while not self.stopped.is_set():
            gpu = self.gpu_pool.try_acquire()
            if gpu is not None:
                return gpu
            self.stopped.wait(self.args.gpu_poll_seconds)
        raise InterruptedError("stopped while waiting for a GPU")

    def release_gpu(self, gpu):
        if self.gpu_pool is not None:
            self.gpu_pool.release(gpu)

    def stop(self, signum, frame):
        self.interrupted = self.interrupted or signum is not None
        self.stopped.set()
        with self.lock:
            for process in self.children:
                process.terminate()

    def launch(self, command, gpu, log_path):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        with log_path.open("a", encoding="utf-8") as output:
            with self.lock:
                if self.stopped.is_set():
                    return False
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
                self.children.add(process)
            try:
                return process.wait() == 0
            finally:
                with self.lock:
                    self.children.discard(process)

    def train(self, jobs):
        pending = queue.Queue()
        for job in jobs:
            pending.put(job)

        def lane(gpu):
            while not self.stopped.is_set():
                try:
                    job = pending.get_nowait()
                except queue.Empty:
                    return
                if self.args.resume and eligible(job, self.args.out_dir):
                    self.compact(job)
                    print("SKIP completed", job["stage"], job["name"], flush=True)
                    continue
                directory = self.args.out_dir / job["stage"] / job["name"]
                directory.parent.mkdir(parents=True, exist_ok=True)
                # A run interrupted before its first checkpoint cannot be
                # resumed exactly. Preserve its artifacts and report it.
                if self.args.resume and (directory / "config.json").exists() and not (directory / "checkpoint.pt").exists():
                    print("NO CHECKPOINT; preserved failed run:", directory, flush=True)
                    continue
                if shutil.disk_usage(self.args.out_dir).free < self.args.min_free_gb * 1024**3:
                    raise OSError("insufficient free disk space; no new job started")
                assigned = self.acquire_gpu(gpu)
                try:
                    if shutil.disk_usage(self.args.out_dir).free < self.args.min_free_gb * 1024**3:
                        raise OSError("insufficient free disk space after waiting for GPU")
                    print("START", job["stage"], job["name"], "GPU", assigned, flush=True)
                    ok = self.launch(training_command(self.args, job), assigned,
                                     directory.parent / (job["name"] + ".console.log"))
                finally:
                    self.release_gpu(assigned)
                print("END", job["stage"], job["name"], "ok" if ok else "failed", flush=True)
                if ok and eligible(job, self.args.out_dir):
                    self.compact(job)

        lanes = [None] * self.args.max_parallel if self.gpu_pool else self.args.gpus
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            futures = [pool.submit(lane, gpu) for gpu in lanes]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                self.stop(None, None)
                raise
        if self.stopped.is_set():
            raise InterruptedError("search interrupted; restart with --resume")

    def compact(self, job):
        if self.args.storage_policy != "compact":
            return
        try:
            from .prune_runs import discard_completed_weights
        except ImportError:
            from prune_runs import discard_completed_weights
        discard_completed_weights(self.args.out_dir / job["stage"] / job["name"],
                                  keep_best=job["stage"] == "long")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="refined")
    ap.add_argument("--out_dir", type=Path)
    ap.add_argument("--data_dir", type=Path, default=Path("data/wikitext103"))
    ap.add_argument("--gpus", default="0,2", help="physical GPU indices/UUIDs, or auto to wait for low-load GPUs")
    ap.add_argument("--max_parallel", type=int, default=2, help="maximum simultaneous jobs in auto mode")
    ap.add_argument("--gpu_min_free_gb", type=float, default=40)
    ap.add_argument("--gpu_max_util", type=int, default=10)
    ap.add_argument("--gpu_idle_seconds", type=float, default=60)
    ap.add_argument("--gpu_poll_seconds", type=float, default=10)
    ap.add_argument("--adam_lrs")
    ap.add_argument("--scaled_lrs")
    ap.add_argument("--screen_iters", type=int)
    ap.add_argument("--long_iters", type=int)
    ap.add_argument("--storage_policy", choices=["compact", "keep"])
    ap.add_argument("--min_free_gb", type=float, default=10,
                    help="refuse new jobs / checkpoint writes below this free-space reserve")
    ap.add_argument("--top_k", type=int, default=2)
    ap.add_argument("--warmup_fraction", type=float, default=.02)
    ap.add_argument("--eval_interval", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--stats_interval", type=int, default=1)
    ap.add_argument("--stats_count", type=int, default=16)
    ap.add_argument("--stats_seed", type=int, default=2026)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--tiny", action="store_true", help="synthetic CPU pipeline checks only")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--report_only", action="store_true")
    args = ap.parse_args()
    for key, value in PRESETS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, Path(value) if key == "out_dir" else value)
    args.out_dir, args.data_dir = args.out_dir.resolve(), args.data_dir.resolve()
    args.gpus = [s.strip() for s in args.gpus.split(",") if s.strip()]
    args.adam_lrs = [float(s) for s in args.adam_lrs.split(",")]
    args.scaled_lrs = [float(s) for s in args.scaled_lrs.split(",")]
    if (not args.gpus or len(set(args.gpus)) != len(args.gpus)
            or len(args.adam_lrs) != len(args.scaled_lrs)
            or any(not math.isfinite(v) or v <= 0 for v in args.adam_lrs + args.scaled_lrs)
            or len(set(args.adam_lrs)) != len(args.adam_lrs) or len(set(args.scaled_lrs)) != len(args.scaled_lrs)
            or not 1 <= args.top_k <= len(args.adam_lrs)
            or min(args.screen_iters, args.long_iters, args.eval_interval) < 1
            or args.long_iters < args.screen_iters
            or not 0 < args.warmup_fraction < 1 or min(args.stats_interval, args.stats_count) < 0):
        ap.error("invalid GPU list, search ranges, budgets or diagnostic settings")
    if not math.isfinite(args.min_free_gb) or args.min_free_gb < 0:
        ap.error("min_free_gb must be finite and nonnegative")
    if (args.max_parallel < 1 or not 0 <= args.gpu_max_util <= 100
            or any(not math.isfinite(v) or v <= 0 for v in
                   (args.gpu_min_free_gb, args.gpu_idle_seconds, args.gpu_poll_seconds))
            or ("auto" in args.gpus and args.gpus != ["auto"])
            or (args.gpus == ["auto"] and args.device != "cuda")):
        ap.error("invalid automatic GPU scheduling settings")
    if args.device == "cpu" and not args.tiny and not (args.status or args.report_only):
        ap.error("CPU execution is only supported for --tiny pipeline checks")
    return args


def show_status(root):
    manifest = read_json(root / "manifest.json")
    if not manifest:
        raise FileNotFoundError("no search manifest")
    state = read_json(root / "search_status.json")
    if state:
        print("SEARCH", state["status"], "stage=" + state["stage"], state.get("error", ""))
    gpu_state = read_json(root / "gpu_wait_status.json")
    if gpu_state:
        print("GPU SCHEDULER", json.dumps(gpu_state))
    jobs = manifest["screen_jobs"] + (read_json(root / "long_jobs.json") or [])
    for job in jobs:
        directory = root / job["stage"] / job["name"]
        result = read_json(directory / "result.json") or {}
        records = directory / "metrics.jsonl"
        progress = result.get("step", 0)
        if records.exists():
            lines = records.read_text().splitlines()
            if lines:
                progress = json.loads(lines[-1])["step"]
        print(job["stage"], job["name"], result.get("status", "pending"), f"{progress}/{job['steps']}")


def main(args):
    try:
        from .search_report import create_report, select_finalists
    except ImportError:
        from search_report import create_report, select_finalists
    if args.status:
        show_status(args.out_dir)
        return
    if args.report_only:
        create_report(args.out_dir)
        return
    settings = vars(args).copy()
    for key in ("resume", "status", "report_only", "gpus", "python", "preset", "max_parallel",
                "gpu_min_free_gb", "gpu_max_util", "gpu_idle_seconds", "gpu_poll_seconds"):
        settings.pop(key)
    settings = json.loads(json.dumps(settings, default=str))
    hashes = {split: file_hash(args.data_dir / f"{split}.bin") for split in ("train", "val", "test")}
    jobs = screen_jobs(args.adam_lrs, args.scaled_lrs, args.screen_iters)
    manifest = dict(settings=settings, data_sha256=hashes, screen_jobs=jobs, protocol="staged_lr_v1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    previous = read_json(args.out_dir / "manifest.json")
    if previous:
        # New storage controls do not change the historical coarse protocol.
        previous["settings"].setdefault("storage_policy", "keep")
        previous["settings"].setdefault("min_free_gb", 10)
        if not args.resume or previous != manifest:
            raise ValueError("search exists or settings/data changed; use the same settings with --resume, or a new out_dir")
    else:
        save_json(args.out_dir / "manifest.json", manifest)
    if args.device == "cuda":
        env = dict(os.environ)
        if args.gpus == ["auto"]:
            env.pop("CUDA_VISIBLE_DEVICES", None)
            count_check = "torch.cuda.device_count() >= 1"
        else:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpus)
            count_check = f"torch.cuda.device_count() == {len(args.gpus)}"
        subprocess.run([args.python, "-c", f"import torch; assert torch.cuda.is_available(); assert {count_check}"], env=env, check=True)
    workers = Workers(args)
    signal.signal(signal.SIGTERM, workers.stop)
    signal.signal(signal.SIGINT, workers.stop)
    stage = "screen"
    try:
        save_json(args.out_dir / "search_status.json", dict(status="running", stage=stage))
        workers.train(jobs)
        long_jobs = choose_long_jobs(jobs, args.out_dir, args.top_k, args.long_iters)
        save_json(args.out_dir / "long_jobs.json", long_jobs)
        create_report(args.out_dir)
        stage = "long"
        save_json(args.out_dir / "search_status.json", dict(status="running", stage=stage))
        workers.train(long_jobs)
        selected = select_finalists(args.out_dir)
        save_json(args.out_dir / "selected_long.json", selected)
        stage = "test"
        save_json(args.out_dir / "search_status.json", dict(status="running", stage=stage))
        # Tests are evaluated only after all long-budget candidates have been
        # compared using validation. Screening never reads test metrics.
        for i, job in enumerate(selected):
            directory = args.out_dir / "long" / job["name"]
            print("TEST best-validation model", job["name"], flush=True)
            command = [args.python, "-u", str(ROOT / "repro/evaluate_test.py"), "--run_dir", str(directory),
                       "--data_dir", str(args.data_dir), "--checkpoint", "best", "--device", args.device]
            if args.device == "cpu":
                command += ["--dtype", "float32"]
            assigned = workers.acquire_gpu(args.gpus[i % len(args.gpus)])
            try:
                ok = workers.launch(command, assigned, args.out_dir / "test.console.log")
            finally:
                workers.release_gpu(assigned)
            if not ok:
                raise RuntimeError("selected-model test evaluation failed; inspect test.console.log")
        create_report(args.out_dir)
        save_json(args.out_dir / "search_status.json", dict(status="completed", stage="finished"))
        print("COMPLETE:", args.out_dir / "report/summary.md", flush=True)
    except BaseException as error:
        save_json(args.out_dir / "search_status.json", dict(
            status="interrupted" if workers.interrupted else "failed", stage=stage, error=str(error)))
        create_report(args.out_dir)
        raise


if __name__ == "__main__":
    main(parse_args())
