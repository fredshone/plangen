"""Training augmentations of encoded batches.

TODO: plan augmentations (e.g. jittering activity and trip durations while
keeping the day at 24 hours) belong here, applied to the encoded plan tensors.
"""

import torch
from torch import Tensor


class LabelDropout:
    def __init__(self, rates: list[float], unknown: list[float]) -> None:
        """Augment encoded labels by replacing each label of each person with its
        unknown value (the unknown token of a categorical or ordinal label, NaN
        for a continuous one) with probability `rates[label]`, so the model
        learns to sample with labels unspecified.

        Args:
            rates (list[float]): Per label, the probability of dropping it.
            unknown (list[float]): Per label, its encoded unknown value.
        """
        if len(rates) != len(unknown):
            raise ValueError("rates and unknown values need one entry per label")
        self.rates = torch.tensor(rates, dtype=torch.float32)
        self.unknown = torch.tensor(unknown, dtype=torch.float32)

    def __call__(self, labels: Tensor) -> Tensor:
        """Drop labels [B, n_labels] (a new tensor; the input is unchanged)."""
        if self.rates.device != labels.device:  # once, after the data moves
            self.rates = self.rates.to(labels.device)
            self.unknown = self.unknown.to(labels.device)
        drop = torch.rand(labels.shape, device=labels.device) < self.rates
        return torch.where(drop, self.unknown.to(labels.dtype), labels)
