import torch


class EarlyStopping:
    """Stop training when a monitored metric stops improving."""

    def __init__(self, patience=5, min_delta=0.0, mode="min"):
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience = max(int(patience), 0)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best_score = None
        self.bad_epochs = 0
        self.should_stop = False

    def _is_improvement(self, score):
        if self.mode == "min":
            return score < self.best_score - self.min_delta
        return score > self.best_score + self.min_delta

    def step(self, score):
        score = float(score)
        if self.best_score is None or self._is_improvement(score):
            self.best_score = score
            self.bad_epochs = 0
            self.should_stop = False
            return False, True

        self.bad_epochs += 1
        if self.bad_epochs > self.patience:
            self.should_stop = True
        return self.should_stop, False


def exclude_ann_err(ref, ans, fs):
    """Exclude known noisy region in addb test fold 5."""
    on = 185 * fs
    off = 212 * fs
    new_ref = [p for p in ref if not (on <= p <= off)]
    new_ans = [p for p in ans if not (on <= p <= off)]
    return new_ref, new_ans

