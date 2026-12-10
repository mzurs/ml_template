"""Optional PyTorch optimizer factory.

This module is not used by the scikit-learn demo. Install the `torch` extra before using it.
Keep optimizer construction separate from the training loop so experiments can change
optimizer settings through configuration.
"""


def build_torch_optimizer(model, config: dict):
    """Build a PyTorch optimizer from a small configuration dictionary."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install PyTorch with `uv sync --extra torch`.") from exc

    name = config.get("name", "adamw").lower()
    learning_rate = float(config.get("learning_rate", 1e-4))
    weight_decay = float(config.get("weight_decay", 0.0))

    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=float(config.get("momentum", 0.9)),
        )
    raise ValueError(f"Unsupported optimizer {name!r}.")
