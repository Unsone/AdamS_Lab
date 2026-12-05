"""One GPU, one run, full batches. CPU/float32 is for smoke testing only."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

try:
    from .adam_s import AdamS, tensor_scales
    from .model import GPT, GPTConfig
    from .prepare_wikitext103 import sha256
    from .diagnostics import select_names, step_statistics
except ImportError:
    from adam_s import AdamS, tensor_scales
    from model import GPT, GPTConfig
    from prepare_wikitext103 import sha256
    from diagnostics import select_names, step_statistics


def write_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def append_json(path, value):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")


def write_scales(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("name\tnumel\traw_rms\ts\tinherited_from", flush=True)
    for row in rows:
        print("\t".join(str(v) for v in row.values()), flush=True)


class BatchStream:
    """Permuted nonoverlapping context blocks; private RNG never used by eval."""
    def __init__(self, data, block_size, batch_size, seed):
        self.data, self.block_size, self.batch_size = data, block_size, batch_size
        self.n = (len(data) - 1) // block_size
        if self.n < 1:
            raise ValueError("training stream shorter than one block + target")
        self.rng = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(self.n, generator=self.rng)
        self.cursor = 0

    def next(self, device):
        indices = []
        while len(indices) < self.batch_size:
            count = min(self.batch_size - len(indices), self.n - self.cursor)
            indices.extend(self.order[self.cursor:self.cursor + count].tolist())
            self.cursor += count
            if self.cursor == self.n:
                self.order = torch.randperm(self.n, generator=self.rng)
                self.cursor = 0
        chunks = [np.array(self.data[i * self.block_size:i * self.block_size + self.block_size + 1],
                           dtype=np.int64) for i in indices]
        tokens = torch.from_numpy(np.stack(chunks)).to(device)
        return tokens[:, :-1], tokens[:, 1:], indices

    def state_dict(self):
        return dict(order=self.order, cursor=self.cursor, rng=self.rng.get_state())

    def load_state_dict(self, state):
        self.order, self.cursor = state["order"], state["cursor"]
        self.rng.set_state(state["rng"])


def learning_rate(step, peak, total, warmup):
    if step <= warmup and warmup:
        return peak * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def amp_context(device, dtype):
    return torch.autocast("cuda", dtype=torch.float16) if dtype == "float16" else nullcontext()


def validate_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if torch.cuda.get_device_capability() == (7, 0) and "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("torch wheel lacks sm_70 required by this V100")
    # New servers may use a different GPU; verify an actual kernel rather than
    # demanding that every wheel contain the previous server's architecture.
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()


def make_optimizer(model, args):
    if args.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999),
                                eps=1e-8, weight_decay=0)
    return AdamS(model.named_parameters(), lr=args.lr, bias_scale=args.bias_scale,
                 dynamic_scale=args.optimizer == "adam_s_dynamic")


@torch.no_grad()
def evaluate(model, data, batch_size, block_size, device, dtype):
    """All validation next-token targets once, including the final short block."""
    model.eval()
    total, count = 0.0, 0
    starts = range(0, len(data) - 1, block_size)
    # Full-length contexts can be batched; final short context is separate.
    full = [s for s in starts if s + block_size < len(data)]
    for offset in range(0, len(full), batch_size):
        chunks = [np.array(data[s:s + block_size + 1], dtype=np.int64)
                  for s in full[offset:offset + batch_size]]
        tokens = torch.from_numpy(np.stack(chunks)).to(device)
        with amp_context(device, dtype):
            loss = model(tokens[:, :-1], tokens[:, 1:])
        n = tokens.size(0) * block_size
        total += float(loss) * n
        count += n
    tail = len(full) * block_size
    if tail < len(data) - 1:
        tokens = torch.tensor(np.array(data[tail:], dtype=np.int64), device=device)[None]
        with amp_context(device, dtype):
            loss = model(tokens[:, :-1], tokens[:, 1:])
        n = tokens.size(1) - 1
        total += float(loss) * n
        count += n
    model.train()
    mean = total / count
    if not math.isfinite(mean):
        raise FloatingPointError("nonfinite validation loss")
    return dict(val_loss=mean, val_ppl=math.exp(mean) if mean < 700 else None,
                val_tokens=count)


def relative_updates(model, before):
    tensors, layers = {}, {}
    for name, p in model.named_parameters():
        old = before[name]
        delta2 = float((p.detach() - old).float().square().sum())
        weight2 = float(old.float().square().sum())
        tensors[name] = math.sqrt(delta2 / weight2) if weight2 else None
        layer = ".".join(name.split(".")[:2]) if name.startswith("h.") else name.split(".")[0]
        d, w = layers.get(layer, (0.0, 0.0))
        layers[layer] = d + delta2, w + weight2
    return dict(tensors=tensors, layers={k: math.sqrt(d / w) if w else None
                                        for k, (d, w) in layers.items()})


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/wikitext103")
    ap.add_argument("--out_dir", default="runs/adam_lr5e-5")
    ap.add_argument("--optimizer", choices=["adam", "adam_s", "adam_s_dynamic"], default="adam")
    ap.add_argument("--bias_scale", type=float, default=1.0,
                    help="Algorithm 4 bias multiplier lambda; paper does not specify its value")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_iters", type=int, default=3150)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--block_size", type=int, default=1024)
    ap.add_argument("--warmup_iters", type=int, default=63)
    ap.add_argument("--eval_interval", type=int, default=250)
    ap.add_argument("--log_interval", type=int, default=10)
    ap.add_argument("--update_interval", type=int, default=50)
    ap.add_argument("--tensor_stats_interval", type=int, default=0,
                    help="per-tensor weight/gradient/update statistics every N steps; 0 disables")
    ap.add_argument("--tensor_stats_count", type=int, default=16,
                    help="random tensor sample size; 0 records all tensors")
    ap.add_argument("--tensor_stats_seed", type=int, default=2026)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--n_layer", type=int, default=12)
    ap.add_argument("--n_head", type=int, default=12)
    ap.add_argument("--n_embd", type=int, default=768)
    ap.add_argument("--vocab_size", type=int, default=50257)
    ap.add_argument("--loss_chunk_size", type=int, default=1024)
    ap.add_argument("--no_activation_checkpointing", action="store_true")
    ap.add_argument("--no_best_model", action="store_true",
                    help="record best validation metrics without retaining inference weights (search screening)")
    ap.add_argument("--min_free_gb", type=float, default=0)
    args = ap.parse_args()
    for key in ("max_iters", "batch_size", "block_size", "eval_interval", "log_interval",
                "update_interval", "n_layer", "n_head", "n_embd", "vocab_size", "loss_chunk_size"):
        if getattr(args, key) <= 0:
            ap.error(f"{key} must be positive")
    if not 0 <= args.warmup_iters < args.max_iters:
        ap.error("warmup_iters must be in [0, max_iters)")
    if args.device == "cpu" and args.dtype != "float32":
        ap.error("CPU smoke tests require --dtype float32")
    if args.bias_scale <= 0:
        ap.error("bias_scale must be positive")
    if args.tensor_stats_interval < 0:
        ap.error("tensor_stats_interval must be nonnegative")
    if args.tensor_stats_count < 0:
        ap.error("tensor_stats_count must be nonnegative")
    if not math.isfinite(args.min_free_gb) or args.min_free_gb < 0:
        ap.error("min_free_gb must be finite and nonnegative")
    return args


def run(args):
    if args.device == "cuda":
        validate_cuda()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    config = GPTConfig(block_size=args.block_size, vocab_size=args.vocab_size,
                       n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                       activation_checkpointing=not args.no_activation_checkpointing,
                       loss_chunk_size=args.loss_chunk_size)
    model = GPT(config).to(args.device)
    selected_names = select_names(dict(model.named_parameters()), args.tensor_stats_count, args.tensor_stats_seed)
    rows = tensor_scales(model.named_parameters(), bias_scale=args.bias_scale)
    init_hash = hashlib.sha256()
    for name, p in model.named_parameters():
        init_hash.update(name.encode())
        init_hash.update(p.detach().cpu().numpy().tobytes())
    optimizer = make_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=args.dtype == "float16")
    data_dir, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists() and not args.resume:
        raise FileExistsError("run exists; use --resume or choose a new out_dir")
    data = {split: np.memmap(data_dir / f"{split}.bin", dtype="<u2", mode="r")
            for split in ("train", "val")}
    for split, tokens in data.items():
        if len(tokens) < 2 or int(tokens.max()) >= args.vocab_size:
            raise ValueError(f"invalid {split} token stream")
    hashes = {split: sha256(data_dir / f"{split}.bin") for split in data}
    provenance = None
    if (data_dir / "metadata.json").exists():
        provenance = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
        for split in data:
            if provenance["splits"][split]["sha256"] != hashes[split]:
                raise ValueError(f"{split} metadata checksum mismatch")
    stream = BatchStream(data["train"], args.block_size, args.batch_size, args.seed)
    configuration = dict(args=vars(args), model=asdict(config), data_sha256=hashes,
                         data_tokens={k: len(v) for k, v in data.items()},
                         data_provenance=provenance, init_sha256=init_hash.hexdigest(),
                         scale_mode={"adam": "none", "adam_s": "fixed_initial_rms",
                                     "adam_s_dynamic": "post_step_tensor_rms"}[args.optimizer],
                         protocol_version=2,
                         environment=dict(torch=torch.__version__, python=platform.python_version(),
                                          gpu=torch.cuda.get_device_name() if args.device == "cuda" else "CPU"))
    start, elapsed, skipped, last_loss = 0, 0.0, 0, None
    history = []
    order_digest = bytes(32)
    if args.resume:
        previous = json.loads((out / "config.json").read_text(encoding="utf-8"))
        old_args, new_args = previous["args"].copy(), vars(args).copy()
        old_args.setdefault("tensor_stats_interval", 0)
        old_args.setdefault("tensor_stats_count", 16)
        old_args.setdefault("tensor_stats_seed", 2026)
        old_args.setdefault("no_best_model", False)
        old_args.setdefault("min_free_gb", args.min_free_gb)
        for key in ("resume", "data_dir", "out_dir"):
            old_args.pop(key, None)
            new_args.pop(key, None)
        if old_args != new_args or previous["data_sha256"] != hashes:
            raise ValueError("resume protocol/data differs from checkpoint run")
        # Trusted local checkpoint only; includes Python/NumPy RNG state.
        saved = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        stream.load_state_dict(saved["stream"])
        torch.set_rng_state(saved["torch_rng"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        start, elapsed, skipped = saved["step"], saved["elapsed"], saved["skipped"]
        history, last_loss = saved["history"], saved["last_loss"]
        order_digest = saved["order_digest"]
        # Discard logs newer than the last durable checkpoint before replay.
        for filename in ("metrics.jsonl", "relative_updates.jsonl", "scales.jsonl", "tensor_stats.jsonl"):
            path = out / filename
            if path.exists():
                entries = [json.loads(s) for s in path.read_text().splitlines()]
                path.write_text("".join(json.dumps(s) + "\n" for s in entries if s["step"] <= start),
                                encoding="utf-8")
    else:
        write_json(out / "config.json", configuration)
        write_scales(out / "s_table.csv", rows)
        if args.tensor_stats_interval:
            params = dict(model.named_parameters())
            write_json(out / "tensor_selection.json", dict(seed=args.tensor_stats_seed,
                names=selected_names, shapes={n: list(params[n].shape) for n in selected_names},
                note="One fixed random subset shared across runs; does not use training RNG."))
    write_json(out / "result.json", dict(status="running", step=start))
    clock_start = time.perf_counter()
    try:
        for step in range(start + 1, args.max_iters + 1):
            lr = learning_rate(step, args.lr, args.max_iters, args.warmup_iters)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y, indices = stream.next(args.device)
            order_digest = hashlib.sha256(order_digest + np.asarray(indices, dtype="<i8").tobytes()).digest()
            optimizer.zero_grad(set_to_none=True)
            with amp_context(args.device, args.dtype):
                loss = model(x, y)
            last_loss = float(loss.detach())
            if not math.isfinite(last_loss):
                raise FloatingPointError("nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.linalg.vector_norm(torch.stack([
                torch.linalg.vector_norm(p.grad.detach().float())
                for p in model.parameters() if p.grad is not None]))
            grad_norm = float(norm)
            if args.dtype == "float32" and not math.isfinite(grad_norm):
                raise FloatingPointError("nonfinite fp32 gradients")
            sample = step % args.update_interval == 0
            detailed = args.tensor_stats_interval > 0 and step % args.tensor_stats_interval == 0
            before = {n: p.detach().clone() for n, p in model.named_parameters()
                      if sample or (detailed and n in selected_names)}
            scales_before = ({n: optimizer.state[p]["s"].clone() for n, p in model.named_parameters() if n in selected_names}
                             if detailed and isinstance(optimizer, AdamS) else None)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            did_skip = scaler.get_scale() < old_scale
            skipped += int(did_skip)
            if detailed:
                append_json(out / "tensor_stats.jsonl", step_statistics(
                    model, before, optimizer, scales_before, step, lr, did_skip, selected_names))
            if sample:
                append_json(out / "relative_updates.jsonl",
                            dict(step=step, skipped=did_skip, **relative_updates(model, before)))
                if isinstance(optimizer, AdamS):
                    append_json(out / "scales.jsonl", dict(step=step, for_next_step=True,
                        mode=configuration["scale_mode"],
                        tensors={n: float(optimizer.state[p]["s"]) for n, p in model.named_parameters()}))
            del before, scales_before
            if step % args.log_interval == 0 or step == args.max_iters:
                metric = dict(step=step, train_loss=last_loss, lr=lr,
                              grad_norm=grad_norm if math.isfinite(grad_norm) else None,
                              skipped=did_skip, skipped_total=skipped, scaler=scaler.get_scale(),
                              data_order_sha256=order_digest.hex())
                append_json(out / "metrics.jsonl", metric)
                print(json.dumps(metric), flush=True)
            if step % args.eval_interval == 0 or step == args.max_iters:
                result = dict(step=step, **evaluate(model, data["val"], args.batch_size,
                                                   args.block_size, args.device, args.dtype))
                history.append(result)
                best_eval = min(history, key=lambda r: r["val_loss"])
                # Reserve enough room for new temporary checkpoint files before
                # replacing old ones. Existing resume files remain intact.
                required = args.min_free_gb * 1024**3
                if required:
                    parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
                    required += 4 * parameter_bytes
                    if shutil.disk_usage(out).free < required:
                        raise OSError("insufficient disk reserve for checkpoint; previous checkpoint retained")
                if result is best_eval and not args.no_best_model:
                    # Inference-only checkpoint; keep the latest full optimizer
                    # checkpoint separately for exact training resumption.
                    torch.save(dict(model=model.state_dict(), step=step, evaluation=result,
                                    data_order_sha256=order_digest.hex()), out / "best_model.tmp")
                    os.replace(out / "best_model.tmp", out / "best_model.pt")
                append_json(out / "metrics.jsonl", result)
                print(json.dumps(result), flush=True)
                if args.device == "cuda":
                    torch.cuda.synchronize()
                runtime = elapsed + time.perf_counter() - clock_start
                saved = dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scaler=scaler.state_dict(), stream=stream.state_dict(),
                             torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                             numpy_rng=np.random.get_state(),
                             cuda_rng=torch.cuda.get_rng_state_all() if args.device == "cuda" else [],
                             elapsed=runtime, skipped=skipped, history=history,
                             last_loss=last_loss, order_digest=order_digest)
                torch.save(saved, out / "checkpoint.tmp")
                os.replace(out / "checkpoint.tmp", out / "checkpoint.pt")
        if args.device == "cuda":
            torch.cuda.synchronize()
        write_json(out / "result.json", dict(status="completed", step=args.max_iters,
                   train_loss=last_loss, elapsed_seconds=elapsed + time.perf_counter() - clock_start,
                   skipped_steps=skipped, data_order_sha256=order_digest.hex(),
                   best_eval=min(history, key=lambda r: r["val_loss"]),
                   final_eval=history[-1], best_val_ppl=min(r["val_ppl"] for r in history
                                                           if r["val_ppl"] is not None)))
    except Exception as error:
        write_json(out / "result.json", dict(status="diverged" if isinstance(error, FloatingPointError)
                                             else "failed", step=step, error=str(error),
                   elapsed_seconds=elapsed + time.perf_counter() - clock_start,
                   train_loss=last_loss if last_loss is not None and math.isfinite(last_loss) else None))
        raise
    finally:
        # Exception tracebacks can retain memmap objects; release file handles
        # explicitly so interrupted runs are also clean on Windows.
        for tokens in data.values():
            tokens._mmap.close()


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run(parse_args())
