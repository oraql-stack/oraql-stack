# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Testing QEC systems on the simulated device: memory experiments run from a registry spec through every layer and
the PPVM backend, sampled, decoded and summarized.

Sits above all layers; only `scripts/` imports it. No file I/O: the scripts own caches and outputs.
  sweep     Point, building a point's documents, sampling and decoding it
  analysis  fits, slopes and cross-check scores shared by the studies
  studies   the run points and summary of each study (`STUDIES[name]`)
  ablation  the error budget of a point by channel origin, exact or sampled with paired arms
"""
