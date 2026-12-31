# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch


def clean_depth(data: torch.Tensor, max_range: float, upside_down: bool = False) -> torch.Tensor:
    """Replace missing depth with ``max_range`` [m], and turn frames upright if the camera is mounted upside down."""
    data = torch.nan_to_num(data, nan=max_range, posinf=max_range)
    return data.flip((-2, -1)) if upside_down else data
