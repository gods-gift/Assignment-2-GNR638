class EarlyStopping:
    """
    Monitors validation loss and stops training when improvement stalls.

    Args:
        patience  (int)  : Epochs to wait after last improvement before stopping.
        min_delta (float): Minimum change in val_loss to count as an improvement.
        verbose   (bool) : Print a message each time the counter increments.
    """

    def __init__(self, patience: int = 5, min_delta: float = 1e-4, verbose: bool = True):
        self.patience   = patience
        self.min_delta  = min_delta
        self.verbose    = verbose

        self.best_loss  = float("inf")
        self.counter    = 0
        self.best_state = None   # stores the best model state_dict
        self.triggered  = False

    def step(self, val_loss: float, model) -> bool:
        """
        Call once per epoch.

        Returns:
            True  → stop training now
            False → continue training
        """
        if val_loss < self.best_loss - self.min_delta:
            # Improvement found — reset counter and snapshot weights
            self.best_loss  = val_loss
            self.counter    = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.verbose:
                print(f"[EarlyStopping] No improvement for {self.counter}/{self.patience} epoch(s)."
                      f"  Best val_loss: {self.best_loss:.4f}")
            if self.counter >= self.patience:
                self.triggered = True
                return True

        return False

    def restore_best_weights(self, model):
        """Load the best snapshot back into the model (call after training loop)."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
            if self.verbose:
                print(f"[EarlyStopping] Restored best weights (val_loss={self.best_loss:.4f})")
