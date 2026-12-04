"""Evaluate completed final checkpoints on held-out test.bin, outside training.

Test metrics never select the learning rate or the checkpoint. Analyze selects
each optimizer's run using FINAL validation perplexity, then reports its test ppl.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

try:
    from .analyze import GRID
    from .model import GPT, GPTConfig
    from .prepare_wikitext103 import sha256
    from .train import evaluate, validate_cuda, write_json
except ImportError:
    from analyze import GRID
    from model import GPT, GPTConfig
    from prepare_wikitext103 import sha256
    from train import evaluate, validate_cuda, write_json


def evaluate_run(directory, data_dir=None, device="cuda", dtype=None, checkpoint="final"):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    result_path = directory / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result["status"] != "completed":
        raise ValueError("test evaluation requires a completed training run")
    dtype = dtype or config["args"]["dtype"]
    if device == "cpu" and dtype != "float32":
        raise ValueError("CPU evaluation requires float32")
    if device == "cuda":
        validate_cuda()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    data_dir = Path(data_dir or config["args"]["data_dir"])
    test_path = data_dir / "test.bin"
    test_hash = sha256(test_path)
    metadata_path = data_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    if metadata:
        for split in ("train", "val"):
            if metadata["splits"][split]["sha256"] != config["data_sha256"][split]:
                raise ValueError("test dataset metadata belongs to a different training dataset")
        if metadata["splits"]["test"]["sha256"] != test_hash:
            raise ValueError("test data checksum mismatch")
    # Only load trusted local checkpoints: RNG state includes Python objects.
    if checkpoint == "best":
        saved = torch.load(directory / "best_model.pt", map_location="cpu", weights_only=True)
        expected = result.get("best_eval")
        if expected is None or saved["evaluation"] != expected or saved["step"] != expected["step"]:
            raise ValueError("best checkpoint does not match completed result")
    elif checkpoint == "final":
        saved = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=False)
        if saved["step"] != result["step"] or saved["order_digest"].hex() != result["data_order_sha256"]:
            raise ValueError("checkpoint does not match completed result")
    else:
        raise ValueError("checkpoint must be final or best")
    evaluation_step = saved["step"]
    model = GPT(GPTConfig(**config["model"]))
    model.load_state_dict(saved["model"])
    del saved
    model.to(device)
    tokens = np.memmap(test_path, dtype="<u2", mode="r")
    try:
        if len(tokens) < 2 or int(tokens.max()) >= config["model"]["vocab_size"]:
            raise ValueError("invalid test token stream")
        metrics = evaluate(model, tokens, config["args"]["batch_size"],
                           config["model"]["block_size"], device, dtype)
    finally:
        tokens._mmap.close()
    report = dict(step=evaluation_step, training_step=result["step"], checkpoint=checkpoint, test_sha256=test_hash,
                  training_result_sha256=sha256(result_path), data_provenance=metadata,
                  device=device, dtype=dtype,
                  **{k.replace("val_", "test_"): v for k, v in metrics.items()})
    write_json(directory / ("test_best_result.json" if checkpoint == "best" else "test_result.json"), report)
    print(directory.name, json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", type=Path, default=Path("runs"))
    ap.add_argument("--data_dir", type=Path)
    ap.add_argument("--run_dir", type=Path, help="evaluate just one run")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--dtype", choices=["float16", "float32"])
    ap.add_argument("--checkpoint", choices=["final", "best"], default="final")
    args = ap.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    directories = [args.run_dir] if args.run_dir else [args.runs_dir / name for name, _, _ in GRID]
    failed = False
    for directory in directories:
        path = directory / "result.json"
        if not path.exists() or json.loads(path.read_text())["status"] != "completed":
            print("Skipping incomplete run:", directory)
            continue
        try:
            evaluate_run(directory, args.data_dir, args.device, args.dtype, args.checkpoint)
        except Exception as error:
            failed = True
            print("Test evaluation failed:", directory, str(error), flush=True)
    raise SystemExit(1 if failed else 0)
