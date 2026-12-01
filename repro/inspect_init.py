"""Export the actual full GPT-2 initialization without starting a training run."""
import argparse
from pathlib import Path

import torch

try:
    from .adam_s import tensor_scales
    from .model import GPT, GPTConfig
    from .train import write_scales
except ImportError:
    from adam_s import tensor_scales
    from model import GPT, GPTConfig
    from train import write_scales


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="repro/results/s_table.csv")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1337)
    model = GPT(GPTConfig())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_scales(args.out, tensor_scales(model.named_parameters()))
    print("Unique parameters:", sum(p.numel() for p in model.parameters()))
