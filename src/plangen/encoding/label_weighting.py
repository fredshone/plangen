"""Per-person loss weights from the joint label combination.

Each function takes integer label keys [N, n_labels] (continuous labels already
binned) and returns weights [N, 1] normalised to mean 1.
"""

import torch
from torch import Tensor


def _counts(keys: Tensor) -> Tensor:
    """How often each row's label combination occurs [N]."""
    _, locs, counts = torch.unique(keys, dim=0, return_counts=True, return_inverse=True)
    return counts[locs].float()


def _normalise(weights: Tensor) -> Tensor:
    return (weights / weights.mean()).unsqueeze(-1)


def unit_weight(keys: Tensor) -> Tensor:
    return torch.ones((keys.shape[0], 1))


def inverse_weight(keys: Tensor) -> Tensor:
    """Inverse frequency of the joint label combination."""
    return _normalise(1 / _counts(keys))


def tempered_weight(keys: Tensor, power: float = 0.5) -> Tensor:
    """Tempered inverse frequency 1 / n^power: 0 is unit, 1 is inverse."""
    return _normalise(_counts(keys).pow(-power))


def inverse_first_weight(keys: Tensor) -> Tensor:
    """Inverse frequency of the first label only."""
    return _normalise(1 / _counts(keys[:, :1]))


def effective_num_weight(keys: Tensor, beta: float = 0.999) -> Tensor:
    """Effective-number-of-samples weighting (Cui et al., 2019) of joint label
    combinations: weight 1 / E_n with E_n = (1 - beta^n) / (1 - beta) for a
    combination seen n times. Softens inverse-frequency weighting (beta -> 1)
    towards uniform (beta -> 0)."""
    effective_num = (1.0 - beta ** _counts(keys)) / (1.0 - beta)
    return _normalise(1.0 / effective_num)


joint_weight_library = {
    "unit": unit_weight,
    "inverse": inverse_weight,
    "tempered": tempered_weight,
    "effective": effective_num_weight,
    "inverse_first": inverse_first_weight,
}
