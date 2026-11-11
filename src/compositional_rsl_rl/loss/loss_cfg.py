# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Simulator-independent configuration for supervised loss terms."""

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(kw_only=True)
class SupervisedLossCfg:
    """A prediction/target loss with explicit network and optimizer ownership."""

    trains: list[str]
    prediction: str
    target: str
    loss_fn: str | Callable = "mse"
    optimizer: str = "joint"
    learning_rate: float | None = None
    weight: float = 1.0
    params: dict = field(default_factory=dict)
    prediction_indices: list[int] | None = None
    """Ordered final-axis indices; None supervises the full prediction."""
    target_indices: list[int] | None = None
    """Ordered final-axis indices; None uses the full target."""
    require_frozen_target: bool = False
    """Require a network target whose entire dependency graph is frozen."""


@dataclass(kw_only=True)
class DistillationLossCfg(SupervisedLossCfg):
    """Match student action means to one frozen teacher on the same rollout observations.

    Declare one named loss per teacher, with its own target, action mapping, and weight.
    Include shared student encoders in trains when they should also receive this gradient.
    """

    prediction: str = "actor"
    trains: list[str] = field(default_factory=lambda: ["actor"])
    require_frozen_target: bool = True


@dataclass(kw_only=True)
class LossesCfg:
    """Extend with named SupervisedLossCfg fields; None disables a term."""


@dataclass(kw_only=True)
class RegularizationLossCfg(SupervisedLossCfg):
    """Apply a stateless unary criterion to a network output, without a target."""

    target: None = None
    loss_fn: str | Callable
