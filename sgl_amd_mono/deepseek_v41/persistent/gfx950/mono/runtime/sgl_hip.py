# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.: atom/mono/runtime/hip_ipc.py
"""Linux ROCm host adapter for ATOM. Use only PyTorch's loaded HIP dependency."""

import ctypes
import os
from pathlib import Path

import torch


def torch_hip():
    if not torch.version.hip:
        raise RuntimeError("ROCm PyTorch required")
    # dlsym on this handle searches libtorch_hip's dependency graph. Loading
    # ROCM_PATH/lib directly can instantiate another HIP runtime with its own
    # current-device state, even when the files have identical build IDs.
    path = Path(torch.__file__).resolve().parent / "lib/libtorch_hip.so"
    lib = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
    lib.hipGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.hipGetDevice.restype = ctypes.c_int
    return lib


def current(runtime, requested=None):
    expected = torch.cuda.current_device()
    if requested is not None:
        device = torch.device(requested)
        if device.type != "cuda" or device.index not in (None, expected):
            raise RuntimeError(
                f"requested {device} but torch current device is {expected}"
            )
    actual = ctypes.c_int(-1)
    runtime.check(
        runtime.library().hipGetDevice(ctypes.byref(actual)), operation="hipGetDevice"
    )
    if actual.value != expected:
        raise RuntimeError(f"HIP device {actual.value} != PyTorch device {expected}")
    return expected


def validate(runtime, pointer, size, expected):
    if not pointer or size <= 0 or current(runtime) != expected:
        raise RuntimeError("invalid allocation or changed device")
    owner = ctypes.c_int(-1)
    span = ctypes.c_size_t()
    # hipPointer_attribute in the host SDK: DEVICE_ORDINAL=9,
    # RANGE_START_ADDR=11 (queried by ATOM), RANGE_SIZE=12.
    for field, result in ((9, owner), (12, span)):
        runtime.check(
            runtime.library().hipPointerGetAttribute(
                ctypes.byref(result), ctypes.c_int(field), ctypes.c_void_p(pointer)
            ),
            operation=f"hipPointerGetAttribute({field})",
        )
    if (
        owner.value != expected
        or span.value < size
        or runtime.get_allocation_base(pointer) != pointer
    ):
        raise RuntimeError(
            f"invalid HIP allocation: owner={owner.value} expected={expected} "
            f"span={span.value} need={size}"
        )


def view(runtime, descriptor, device, size, allocate):
    rank = current(runtime, device)
    ptr = allocate(size)
    tensor = torch.as_tensor(descriptor(ptr, size), device=device)
    if (
        tensor.device.index != rank
        or tensor.device.type != "cuda"
        or tensor.data_ptr() != ptr
        or tensor.nbytes != size
        or tensor.dtype != torch.uint8
        or not tensor.is_contiguous()
    ):
        raise RuntimeError(
            "ATOM uncached storage must be a zero-copy local device view"
        )
    return tensor
