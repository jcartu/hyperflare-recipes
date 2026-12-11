# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-KV Flare v0.7.4 diffusion recipe for black-forest-labs/FLUX.1-schnell."""

from .recipe import RECIPE, FluxSchnellParameters, prepare, usage

__all__ = ["RECIPE", "FluxSchnellParameters", "prepare", "usage"]
