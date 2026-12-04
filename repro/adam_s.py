"""Paper Adam-S (fixed RMS) and a separate post-update RMS extension."""
import math
import statistics

import torch
from torch.optim import Optimizer


@torch.no_grad()
def tensor_scales(named_parameters, bias_scale=1.0):
    """Deduplicated parameter rows; resolve biases by name, never proximity."""
    params = dict(named_parameters)
    raw = {name: float(p.detach().float().square().mean().sqrt())
           for name, p in params.items()}
    rows = []
    for name, p in params.items():
        s, inherited = raw[name], ""
        if not math.isfinite(s):
            raise ValueError(f"nonfinite initialization: {name}")
        if name.endswith("bias"):
            paired = name.removesuffix("bias") + "weight"
            if paired not in raw or raw[paired] <= 0:
                raise ValueError(f"bias tensor {name} has no positive paired weight")
            s, inherited = bias_scale * raw[paired], paired
        elif s == 0:
            raise ValueError(f"zero non-bias tensor {name} has no initialization scale")
        rows.append(dict(name=name, numel=p.numel(), raw_rms=raw[name],
                         s=s, inherited_from=inherited))
    return rows


class AdamS(Optimizer):
    """Accept named_parameters() to guarantee correct zero-bias inheritance.

    Unnamed parameter iterables retain the reference script's weight-then-bias
    convention. Training always uses names. Parameters stay fp32 under AMP.
    dynamic_scale=True stores RMS(w after step) for the next step. At step zero
    biases use lambda times paired weight RMS; thereafter dynamic biases use
    their own RMS, without lambda, a floor, smoothing, or a ratio correction.
    """
    def __init__(self, params, lr=5e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, dynamic_scale=False, bias_scale=1.0):
        params = list(params)
        named = bool(params) and isinstance(params[0], tuple)
        if lr < 0 or eps < 0 or weight_decay < 0 or bias_scale <= 0 or not all(0 <= b < 1 for b in betas):
            raise ValueError("invalid AdamS hyperparameters")
        if named:
            names = dict(params)
            rows = tensor_scales(params, bias_scale=bias_scale)
            values = list(names.values())
        else:
            values = params
            rows, previous = [], 1.0
            for p in values:
                s = float(p.detach().float().square().mean().sqrt())
                if not math.isfinite(s):
                    raise ValueError("nonfinite initialization")
                previous = s if s != 0 else previous
                rows.append({"s": previous})
        super().__init__(values, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                     dynamic_scale=dynamic_scale, bias_scale=bias_scale))
        for p, row in zip(values, rows):
            self.state[p]["s"] = torch.tensor(row["s"], device=p.device, dtype=torch.float32)
            self.state[p]["step"] = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("AdamS requires dense gradients")
                st = self.state[p]
                st["step"] += 1
                if "m" not in st:
                    st["m"], st["v"] = torch.zeros_like(p), torch.zeros_like(p)
                m, v = st["m"], st["v"]
                m.mul_(beta1).add_(p.grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
                denom = (v / (1 - beta2 ** st["step"])).sqrt_().add_(group["eps"])
                update = (m / (1 - beta1 ** st["step"])) / denom
                update.mul_(st["s"])
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])
            if group.get("dynamic_scale", False):
                # Refresh only AFTER this optimizer step. GradScaler skips
                # step() entirely on overflow, so both parameters and s stay put.
                # After initialization each tensor, including biases, uses its
                # OWN RMS; an exactly zero RMS remains zero (no hidden floor).
                for p in group["params"]:
                    self.state[p]["s"].copy_(p.detach().float().square().mean().sqrt())
        return loss

    def s_stats(self):
        vals = [float(self.state[p]["s"]) for g in self.param_groups for p in g["params"]]
        return dict(n=len(vals), min=min(vals), median=statistics.median(vals),
                    max=max(vals), mean=statistics.mean(vals),
                    ratio=max(vals) / min(vals) if min(vals) > 0 else None)
