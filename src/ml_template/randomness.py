"""Central place to set random seeds.

A seed improves repeatability but does not guarantee bit-for-bit reproducibility on every
GPU, CUDA version, distributed setup, or nondeterministic kernel. Record software and
hardware context as well as the seed.
"""

import random


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch when those libraries are installed."""
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
