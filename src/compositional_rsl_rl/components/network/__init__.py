# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reusable network implementations and their configurations."""

from .attention_map import AttentionMapEncoder, AttentionMapNetwork
from .network_cfg import (
    AttentionMapNetworkCfg,
    GaussianLatentNetworkCfg,
    PointNetNetworkCfg,
    ResidualNetworkCfg,
    TCNNetworkCfg,
    TransformerNetworkCfg,
    VAEEncoderNetworkCfg,
)
from .pointnet import PointNetEncoder, PointNetNetwork
from .residual import LinearNetwork, ResidualNetwork
from .tcn import TCNEncoder, TCNNetwork
from .transformer import TransformerEncoder, TransformerNetwork
from .vae import GaussianLatentNetwork, VAEEncoderNetwork

__all__ = [
    "VAEEncoderNetwork",
    "GaussianLatentNetwork",
    "TCNNetwork",
    "TCNEncoder",
    "VAEEncoderNetworkCfg",
    "GaussianLatentNetworkCfg",
    "TCNNetworkCfg",
    "AttentionMapEncoder",
    "AttentionMapNetwork",
    "AttentionMapNetworkCfg",
    "LinearNetwork",
    "PointNetEncoder",
    "PointNetNetwork",
    "PointNetNetworkCfg",
    "ResidualNetwork",
    "ResidualNetworkCfg",
    "TransformerEncoder",
    "TransformerNetwork",
    "TransformerNetworkCfg",
]
