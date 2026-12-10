# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Causal temporal encoder adapted from jnskkmhr/rsl_rl feature/encoder."""

import math

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import HiddenState
from rsl_rl.utils import resolve_nn_activation
from tensordict import TensorDict
from torch import nn


class _CausalBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, kernel_size: int, dilation: int, activation: str) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(input_dim, output_dim, kernel_size, padding=self.padding, dilation=dilation)
        self.residual = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.norm = nn.LayerNorm(output_dim)
        self.activation = resolve_nn_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x.transpose(1, 2))
        if self.padding:
            y = y[:, :, : -self.padding]
        return self.activation(self.norm(y.transpose(1, 2) + self.residual(x)))


class TCNEncoder(nn.Module):
    """Encode oldest-to-newest frames with causal residual convolutions and temporal pooling.

    All frame outputs are projected, flattened and mapped by a linear layer to the
    feature (not just the final frame). That layer has no activation, so the feature
    can match an unbounded target such as a teacher latent mean.
    """

    def __init__(
        self,
        history_length: int,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        kernel_size: int,
        dilations: list[int] | tuple[int, ...],
        activation: str,
    ) -> None:
        """Construct causal blocks and the linear feature layer over all frames."""
        super().__init__()
        self.history_length = history_length
        self.input_dim = input_dim
        layers = []
        width = input_dim
        for hidden, dilation in zip(hidden_dims, dilations):
            layers.append(_CausalBlock(width, hidden, kernel_size, dilation, activation))
            width = hidden
        self.blocks = nn.Sequential(*layers)
        self.projection = nn.Linear(width, output_dim)
        self.feature = nn.Linear(history_length * output_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = list(x.shape[:-1]) + [-1]
        frames = x.reshape(-1, self.history_length, self.input_dim)
        projected = self.projection(self.blocks(frames)).flatten(start_dim=1)
        return self.feature(projected).reshape(shape)


class TCNNetwork(MLPModel):
    """A named temporal feature term consuming one [batch, history, channels] observation.

    History is supplied by the environment, oldest first; this network has no hidden
    state. Defaults reproduce the original two dilation-one residual blocks.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        kernel_size: int = 3,
        dilations: list[int] | None = None,
    ) -> None:
        """Infer fixed history dimensions and construct a vector feature term."""
        keys = obs_groups[obs_set]
        if len(keys) != 1 or len(obs[keys[0]].shape[len(obs.batch_size) :]) != 2:
            raise ValueError("TCNNetwork requires one [batch, history, channels] observation.")
        if obs_normalization or distribution_cfg is not None:
            raise ValueError("TCN feature terms do not normalize frames or have an action distribution.")
        if not hidden_dims or min(hidden_dims) < 1 or kernel_size < 1:
            raise ValueError("TCN hidden dimensions and kernel_size must be positive.")
        dilations = [1] * len(hidden_dims) if dilations is None else dilations
        if len(dilations) != len(hidden_dims) or min(dilations) < 1:
            raise ValueError("Provide one positive dilation per TCN block.")
        self.input_shape = tuple(obs[keys[0]].shape[len(obs.batch_size) :])
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=[], activation=activation)
        self.mlp = TCNEncoder(*self.input_shape, output_dim, hidden_dims, kernel_size, dilations, activation)

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        return obs_groups[obs_set], math.prod(self.input_shape)

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Flatten only the history/channel axes, retaining rollout batch dimensions."""
        return obs[self.obs_groups[0]].reshape(*obs.batch_size, self.obs_dim)
