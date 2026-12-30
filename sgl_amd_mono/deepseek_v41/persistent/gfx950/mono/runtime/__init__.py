# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/mono/runtime/__init__.py
"""Host-side mechanisms of a mono runner, one module each (imported directly, so
the ones without an AITER dependency load without it): ``consensus`` (TP-uniform
decisions), ``peer_memory`` (symmetric peer buffers), ``abi`` (kernel argument
tables), ``compile`` (compile-only builds)."""
