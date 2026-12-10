"""Optional Hugging Face Accelerate integration point.

Accelerate prepares models, optimizers, and dataloaders for the selected distributed
environment. The exact preparation belongs in the PyTorch training pipeline; this helper
only creates the Accelerator object.
"""


def create_accelerator(**kwargs):
    """Create an Accelerate Accelerator, with a clear optional-dependency error."""
    try:
        from accelerate import Accelerator
    except ImportError as exc:
        raise RuntimeError(
            "Install the NLP/accelerate extras before using distributed training."
        ) from exc
    return Accelerator(**kwargs)
