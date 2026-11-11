# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stateless criteria usable through SupervisedLossCfg.loss_fn."""

import torch
from torch.nn import functional


def cosine_distance(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    """Return mean cosine distance over final-axis feature vectors (zero vectors have distance one)."""
    return (1.0 - functional.cosine_similarity(prediction, target, dim=-1, eps=eps)).mean()


def gaussian_kl(parameters: torch.Tensor, free_nats: float = 0.0) -> torch.Tensor:
    """Mean per-dimension KL of concatenated (mean, log variance) against N(0, I).

    free_nats is a per-dimension tolerance subtracted before clamping at zero.
    """
    if parameters.shape[-1] < 2 or parameters.shape[-1] % 2 or free_nats < 0:
        raise ValueError("KL requires an even Gaussian parameter width and nonnegative free_nats.")
    mean, log_variance = parameters.chunk(2, dim=-1)
    kl = 0.5 * (mean.square() + log_variance.exp() - 1.0 - log_variance)
    return (kl - free_nats).clamp_min(0).mean()
