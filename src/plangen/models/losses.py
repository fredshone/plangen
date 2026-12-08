"""Loss terms, each per person [B]; combine them with `person_mean`."""

import torch
from torch import Tensor
from torch.nn import functional as F


def categorical_nll(log_probs: Tensor, targets: Tensor, weights: Tensor) -> Tensor:
    """Weighted NLL of a categorical feature (e.g. activity or mode), summed
    over steps.

    Args:
        log_probs (Tensor): [B, L, C] log-probabilities.
        targets (Tensor): [B, L] tokens.
        weights (Tensor): [B, L] step weights.
    """
    nll = F.nll_loss(log_probs.transpose(1, 2), targets.long(), reduction="none")
    return (nll * weights).sum(-1)


def squared_error(preds: Tensor, targets: Tensor, weights: Tensor) -> Tensor:
    """Weighted squared error of a continuous feature (e.g. duration or
    distance), summed over steps (all [B, L])."""
    return ((preds - targets).pow(2) * weights).sum(-1)


def gaussian_kl(
    mu_q: Tensor,
    log_var_q: Tensor,
    mu_p: Tensor,
    log_var_p: Tensor,
    free_bits: float = 0.0,
) -> Tensor:
    """KL(q || p) between diagonal Gaussians [B, D], summed over dimensions.

    Free bits are applied per person: each person's per-dimension KL below
    `free_bits` is clamped to it (so not penalised further). This is stricter
    than Kingma et al. (2016), who clamp the batch-mean KL of each dimension.
    """
    # var_q / var_p as one exp of the difference (no overflow or underflow of
    # the separate variances), and a multiply by 1 / var_p, not a division
    log_ratio = log_var_q - log_var_p
    kl = 0.5 * (
        log_ratio.exp() + (mu_q - mu_p).pow(2) * (-log_var_p).exp() - 1 - log_ratio
    )
    return torch.clamp(kl, min=free_bits).sum(-1)


def person_mean(losses: Tensor, weights: Tensor) -> Tensor:
    """Batch mean of per-person losses [B] weighted per person [B]."""
    if losses.shape != weights.shape:
        raise ValueError(f"shapes differ: {losses.shape} vs {weights.shape}")
    return (losses * weights).mean()
