# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/kernels/__init__.py
"""The V4.1 mono layer kernels and the stages they are built from.

Each stage reproduces the rounding of the original kernel it replaces (the
reduction trees, the contractions, the quantization rules), as recorded in
each module; only the split of a long reduction may differ.
"""
