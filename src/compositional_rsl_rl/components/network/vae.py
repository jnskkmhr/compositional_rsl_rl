# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Variational encoders with explicit deterministic and sampled graph outputs."""

from typing import Any

import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from torch import nn


class VAEEncoderNetwork(MLPModel):
    """Return concatenated Gaussian mean and log variance; output_dim is twice the latent width.

    Use GaussianLatentNetwork(sample=False) for a deterministic PPO policy and a
    separate sample=True term for the reconstruction decoder. Sampling never changes
    the policy's action likelihood between collection and PPO updates.
    """

    def __init__(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int, **kwargs: Any
    ) -> None:
        """Construct the parameter MLP and validate the Gaussian output contract."""
        if not isinstance(output_dim, int) or output_dim < 2 or output_dim % 2:
            raise ValueError("VAEEncoderNetwork output_dim must be twice a positive latent width.")
        if kwargs.get("distribution_cfg") is not None:
            raise ValueError("VAE parameters cannot have an action distribution.")
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)


class _GaussianLatent(nn.Module):
    def __init__(self, sample: bool) -> None:
        super().__init__()
        self.sample = sample

    def forward(self, parameters: torch.Tensor) -> torch.Tensor:
        mean, log_variance = parameters.chunk(2, dim=-1)
        if self.sample and self.training:
            return mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        return mean


class GaussianLatentNetwork(MLPModel):
    """Parameter-free mean or reparameterized sample of a named VAE encoder output.

    Sampling is enabled only in training mode. Frozen teachers and exported policies
    therefore always use the mean, even when the enclosing graph is training.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        sample: bool = False,
        **kwargs: Any,
    ) -> None:
        """Select the mean or sample without introducing learned projection parameters."""
        if kwargs.get("obs_normalization", False) or kwargs.get("distribution_cfg") is not None:
            raise ValueError("Gaussian latent terms require unnormalized parameters and no distribution.")
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        if self.obs_dim != 2 * output_dim:
            raise ValueError("Gaussian latent input must concatenate mean and log variance of output_dim each.")
        self.mlp = _GaussianLatent(sample)
