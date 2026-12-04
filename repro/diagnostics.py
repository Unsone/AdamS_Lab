"""Observed per-tensor step statistics; does not alter gradients or updates."""
import math
import random

import torch


def select_names(names, count=16, seed=2026):
    """Private RNG: selecting tensors must not consume the training RNG."""
    names = sorted(names)
    return sorted(random.Random(seed).sample(names, min(count, len(names)))) if count else names


@torch.no_grad()
def step_statistics(model, before, optimizer, scales_before, step, lr, skipped, parameter_names=None):
    """Norms are L2; delta is the actual post-step minus pre-step parameter.

    Gradients are the current minibatch gradients AFTER AMP unscale. Zero weight
    norm gives an undefined relative update (None), rather than an invented floor.
    """
    names, values, has_grad, sizes = [], [], [], []
    selected = set(parameter_names) if parameter_names is not None else None
    for name, p in model.named_parameters():
        if selected is not None and name not in selected:
            continue
        old = before[name]
        grad = p.grad
        weight_norm = old.float().norm()
        post_norm = p.detach().float().norm()
        delta_norm = (p.detach() - old).float().norm()
        grad_norm = grad.detach().float().norm() if grad is not None else p.new_full((), float("nan"))
        used = scales_before[name] if scales_before is not None else p.new_ones(())
        next_scale = optimizer.state[p]["s"] if scales_before is not None else p.new_ones(())
        names.append(name)
        sizes.append(p.numel())
        has_grad.append(grad is not None)
        values.append(torch.stack([weight_norm, post_norm, grad_norm, delta_norm, used, next_scale]))
    # One device transfer for all scalars, avoiding .item() sync per parameter.
    scalar_rows = torch.stack(values).cpu().tolist()
    records = {}
    for name, size, gradient_exists, row in zip(names, sizes, has_grad, scalar_rows):
        w, post, grad, delta, used, next_scale = [v if math.isfinite(v) else None for v in row]
        records[name] = dict(numel=size, weight_norm_before=w, weight_norm_after=post,
                             weight_rms_before=w / math.sqrt(size) if w is not None else None,
                             weight_rms_after=post / math.sqrt(size) if post is not None else None,
                             has_grad=gradient_exists, grad_norm=grad,
                             grad_finite=grad is not None if gradient_exists else None,
                             grad_rms=grad / math.sqrt(size) if grad is not None else None,
                             update_norm=delta,
                             relative_update=delta / w if delta is not None and w else None,
                             scale_used=used, scale_next=next_scale)
    return dict(step=step, lr=lr, skipped=skipped, tensors=records)
