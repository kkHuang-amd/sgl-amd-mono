# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/mono/plan/__init__.py
"""Build-time contracts of a mono kernel, plain Python (no torch, no FlyDSL):
``trace`` records a kernel's mailbox accesses while it is traced, ``check`` proves
the recorded hand-offs against the regions' declarations."""
