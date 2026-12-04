"""Exercise all six CLI runs with synthetic data, never formal evidence."""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    from .analyze import GRID
except ImportError:
    from analyze import GRID


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("smoke"))
    args = ap.parse_args()
    data = args.root / "data"
    data.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", 521), ("val", 149), ("test", 133)):
        (np.arange(count) % 79).astype("<u2").tofile(data / f"{split}.bin")
    for name, optimizer, lr in GRID:
        subprocess.run([sys.executable, str(Path(__file__).with_name("train.py")),
                        "--data_dir", str(data), "--out_dir", str(args.root / "runs" / name),
                        "--optimizer", optimizer, "--lr", str(lr), "--device", "cpu",
                        "--dtype", "float32", "--max_iters", "4", "--warmup_iters", "1",
                        "--batch_size", "2", "--block_size", "16", "--n_layer", "2",
                        "--n_head", "2", "--n_embd", "32", "--vocab_size", "79",
                        "--loss_chunk_size", "7", "--log_interval", "1",
                        "--eval_interval", "2", "--update_interval", "2"], check=True)
    print(f"Synthetic runs complete. Analyze separately: python repro/analyze.py --runs_dir {args.root / 'runs'} --out_dir {args.root / 'results'}")
