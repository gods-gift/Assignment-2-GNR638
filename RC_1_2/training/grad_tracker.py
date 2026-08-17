"""
grad_tracker.py
===============
Utilities for recording per-layer gradient L2 norms during training.

Usage inside a training loop (after loss.backward(), before optimizer.step()):

    scaler.unscale_(optimizer)          # mandatory with AMP so norms are real-scale
    batch_norms = snapshot_grad_norms(model)
    epoch_norms_accumulator.append(batch_norms)

After the epoch loop:

    avg_norms = average_grad_norms(epoch_norms_accumulator)
"""


def snapshot_grad_norms(model) -> dict:
    """
    Return {param_name: float} for every trainable parameter that
    currently has a gradient.  Values are the L2 (Frobenius) norm.
    """
    norms = {}
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            norms[name] = float(param.grad.detach().norm(2).item())
    return norms


def average_grad_norms(batch_norm_list: list) -> dict:
    """
    Given a list of per-batch norm dicts, return their element-wise mean.
    Keys present in any dict but missing from others are treated as 0.
    """
    if not batch_norm_list:
        return {}

    all_keys = set()
    for d in batch_norm_list:
        all_keys.update(d.keys())

    averaged = {}
    n = len(batch_norm_list)
    for key in all_keys:
        averaged[key] = sum(d.get(key, 0.0) for d in batch_norm_list) / n

    return averaged