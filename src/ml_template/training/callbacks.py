"""Small callback primitives for custom training loops.

A callback is a hook that reacts to training events. Keep callbacks independent from a
specific model architecture where possible.
"""


class EarlyStopping:
    """Track a monitored scalar and request stopping after patience non-improving epochs."""

    def __init__(self, patience: int = 3, min_delta: float = 0.0, mode: str = "min"):
        if patience < 1:
            raise ValueError("patience must be at least 1.")
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'.")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = None
        self.bad_epochs = 0

    def update(self, value: float) -> bool:
        """Return True when training should stop."""
        improved = (
            self.best is None
            or (value < self.best - self.min_delta if self.mode == "min"
                else value > self.best + self.min_delta)
        )
        if improved:
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience
