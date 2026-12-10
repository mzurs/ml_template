"""Optional PyTorch loss-function factory.

Loss selection is task-specific. Classification, regression, language modelling, metric
learning, and reinforcement learning do not share one universal loss.
"""


def build_torch_loss(name: str, **kwargs):
    """Create a common PyTorch loss by name."""
    try:
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError("Install PyTorch with `uv sync --extra torch`.") from exc

    losses = {
        "cross_entropy": nn.CrossEntropyLoss,
        "binary_cross_entropy_with_logits": nn.BCEWithLogitsLoss,
        "mse": nn.MSELoss,
        "l1": nn.L1Loss,
    }
    if name not in losses:
        raise ValueError(f"Unsupported loss {name!r}. Available: {sorted(losses)}")
    return losses[name](**kwargs)
