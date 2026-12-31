# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrains shared by the locomotion tasks."""

import isaaclab.terrains as terrain_gen

STAIRS_CFG = dict(
    proportion=0.2,
    step_height_range=(0.05, 0.35),
    step_width=0.3,
    platform_width=3.0,
    border_width=1.0,
    holes=False,
    convert_to_heightfield=False,
)
SLOPE_CFG = dict(
    proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25, convert_to_heightfield=False
)

ROUGH_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(**STAIRS_CFG),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(**STAIRS_CFG),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.2,
            grid_width=0.45,
            grid_height_range=(0.05, 0.2),
            platform_width=2.0,
            convert_to_heightfield=False,
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.2,
            noise_range=(0.02, 0.10),
            noise_step=0.02,
            border_width=0.25,
            convert_to_heightfield=False,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(**SLOPE_CFG),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(**SLOPE_CFG),
    },
)
"""Stairs, boxes, rough ground and slopes. Same values as Isaac Lab's G1 teacher and depth student."""
