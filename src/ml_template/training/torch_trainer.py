"""Optional, minimal PyTorch supervised trainer.

This is a starting point for tensor-based projects. It assumes each DataLoader batch is
`(inputs, targets)` and the model returns logits/predictions accepted by `loss_fn`.
NLP and vision tasks may need custom batch unpacking, gradient handling, generation logic,
or metrics. Extend this class deliberately rather than trying to make one trainer solve
every possible task.

Install PyTorch with `uv sync --extra torch` before importing this module.
"""

from pathlib import Path


class TorchTrainer:
    """A small supervised PyTorch loop with AMP and gradient accumulation."""

    def __init__(
        self,
        model,
        optimizer,
        loss_fn,
        device: str | None = None,
        accumulation_steps: int = 1,
        max_grad_norm: float | None = 1.0,
        use_amp: bool = False,
        scheduler=None,
    ):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Install PyTorch with `uv sync --extra torch`.") from exc

        self.torch = torch
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.accumulation_steps = max(1, accumulation_steps)
        self.max_grad_norm = max_grad_norm
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.scheduler = scheduler
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def fit(self, train_loader, validation_loader, epochs: int, checkpoint_path: Path | None = None):
        """Train for a fixed number of epochs and return a history dictionary."""
        history = {"train_loss": [], "validation_loss": []}
        for epoch in range(epochs):
            train_loss = self._run_epoch(train_loader, training=True)
            validation_loss = self._run_epoch(validation_loader, training=False)
            history["train_loss"].append(train_loss)
            history["validation_loss"].append(validation_loss)

            if self.scheduler is not None:
                self.scheduler.step()

            if checkpoint_path is not None:
                self.save_checkpoint(checkpoint_path, epoch + 1, history)

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"train_loss={train_loss:.5f} | validation_loss={validation_loss:.5f}"
            )
        return history

    def _run_epoch(self, loader, training: bool) -> float:
        torch = self.torch
        self.model.train(training)
        if training:
            self.optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        total_examples = 0
        number_of_batches = len(loader)

        for batch_index, (inputs, targets) in enumerate(loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            batch_size = int(targets.shape[0])

            with torch.set_grad_enabled(training):
                with torch.autocast(
                    device_type=self.device.type,
                    enabled=self.use_amp,
                ):
                    outputs = self.model(inputs)
                    loss = self.loss_fn(outputs, targets)

                if training:
                    self.scaler.scale(loss / self.accumulation_steps).backward()
                    is_update_step = (
                        (batch_index + 1) % self.accumulation_steps == 0
                        or batch_index + 1 == number_of_batches
                    )
                    if is_update_step:
                        self.scaler.unscale_(self.optimizer)
                        if self.max_grad_norm is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.max_grad_norm
                            )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.detach().item()) * batch_size
            total_examples += batch_size

        return total_loss / max(total_examples, 1)

    def save_checkpoint(self, path: Path, epoch: int, history: dict) -> None:
        """Save resumable model/optimizer state; create the parent folder if needed."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "history": history,
            },
            path,
        )
