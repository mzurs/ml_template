"""Hardware discovery helpers.

Keep device discovery in one place. Avoid embedding `torch.cuda.is_available()` checks
throughout model, data, and evaluation code.
"""


def get_device_info() -> dict:
    """Return a small hardware summary without requiring PyTorch."""
    info = {"torch_available": False, "cuda_available": False, "device_count": 0}
    try:
        import torch
    except ImportError:
        return info

    info["torch_available"] = True
    info["cuda_available"] = torch.cuda.is_available()
    info["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if torch.cuda.is_available():
        info["devices"] = [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ]
    else:
        info["devices"] = ["cpu"]
    return info
