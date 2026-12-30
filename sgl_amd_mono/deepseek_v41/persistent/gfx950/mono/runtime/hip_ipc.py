# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Small ctypes wrapper for HIP allocation and IPC memory operations."""

from __future__ import annotations

import ctypes

HIP_IPC_HANDLE_BYTES = 64
HIP_DEVICE_MALLOC_UNCACHED = 0x3
_UNCACHED_PAGE = 4096
_RANGE_START_ADDR = 11


class _HipIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * HIP_IPC_HANDLE_BYTES)]


class HipRuntime:
    """Load HIP once and expose the host operations used by peer-memory wrappers."""

    def __init__(self, library=None) -> None:
        self._library = library
        self._configured_library = None

    def library(self):
        """Return the configured HIP ctypes library, loading it on first use."""

        if self._library is None:
            from .sgl_hip import torch_hip

            self._library = torch_hip()
        self._configure(self._library)
        return self._library

    def _configure(self, library) -> None:
        if self._configured_library is library:
            return
        library.hipIpcGetMemHandle.restype = ctypes.c_int
        library.hipIpcGetMemHandle.argtypes = [
            ctypes.POINTER(_HipIpcMemHandle),
            ctypes.c_void_p,
        ]
        library.hipIpcOpenMemHandle.restype = ctypes.c_int
        library.hipIpcOpenMemHandle.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            _HipIpcMemHandle,
            ctypes.c_uint,
        ]
        library.hipIpcCloseMemHandle.restype = ctypes.c_int
        library.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        library.hipGetErrorString.restype = ctypes.c_char_p
        library.hipGetErrorString.argtypes = [ctypes.c_int]
        library.hipPointerGetAttribute.restype = ctypes.c_int
        library.hipPointerGetAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        library.hipExtMallocWithFlags.restype = ctypes.c_int
        library.hipExtMallocWithFlags.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        library.hipFree.restype = ctypes.c_int
        library.hipFree.argtypes = [ctypes.c_void_p]
        library.hipMemset.restype = ctypes.c_int
        library.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        library.hipDeviceSynchronize.restype = ctypes.c_int
        library.hipDeviceSynchronize.argtypes = []
        self._configured_library = library

    def check(self, error: int, *, operation: str) -> None:
        """Raise a descriptive exception when a HIP call fails."""

        if int(error) == 0:
            return
        try:
            value = self.library().hipGetErrorString(int(error))
            message = (
                value.decode("utf-8", errors="replace")
                if value
                else f"hipError({error})"
            )
        except Exception:  # noqa: BLE001 - decoding the message must not mask the error
            message = f"hipError({error})"
        raise RuntimeError(f"{operation} failed: {message}")

    def get_allocation_base(self, device_pointer: int) -> int:
        """Return the hipMalloc allocation base containing ``device_pointer``."""

        base = ctypes.c_void_p()
        error = self.library().hipPointerGetAttribute(
            ctypes.byref(base),
            ctypes.c_int(_RANGE_START_ADDR),
            ctypes.c_void_p(int(device_pointer)),
        )
        self.check(error, operation="hipPointerGetAttribute(RANGE_START_ADDR)")
        if base.value is None:
            raise RuntimeError(
                "hipPointerGetAttribute(RANGE_START_ADDR) returned a null allocation base"
            )
        return int(base.value)

    def allocate_uncached(
        self, size: int, flags: int = HIP_DEVICE_MALLOC_UNCACHED
    ) -> int:
        """Allocate and zero uncached device memory, returning its raw pointer
        once the zeros are in memory.

        The size is rounded up to whole 4 KiB pages: ``hipIpcGetMemHandle``
        refuses an uncached allocation under 2 MiB that is not. ``flags``:
        ``HIP_DEVICE_MALLOC_FINEGRAINED`` for fine-grained (coherent, cached)
        memory instead."""

        if size < 1:
            raise ValueError(f"allocation size must be positive, got {size}")
        size = -(-int(size) // _UNCACHED_PAGE) * _UNCACHED_PAGE
        buffer = ctypes.c_void_p()
        from .sgl_hip import current, validate

        device = current(self)
        error = self.library().hipExtMallocWithFlags(
            ctypes.byref(buffer),
            ctypes.c_size_t(size),
            ctypes.c_uint(flags),
        )
        self.check(error, operation="hipExtMallocWithFlags")
        if buffer.value is None:
            raise RuntimeError("hipExtMallocWithFlags returned a null pointer")
        validate(self, buffer.value, size, device)
        error = self.library().hipMemset(buffer, 0, ctypes.c_size_t(size))
        if int(error) != 0:
            cleanup_error = self.library().hipFree(buffer)
            try:
                self.check(error, operation="hipMemset")
            except RuntimeError as exc:
                if int(cleanup_error) != 0:
                    raise RuntimeError(
                        f"{exc}; cleanup hipFree also failed with hipError({cleanup_error})"
                    ) from exc
                raise
        self.check(error, operation="hipMemset")
        # hipMemset may return before the fill lands: a peer that writes into
        # the buffer once it holds the IPC handle would have that write erased
        self.check(
            self.library().hipDeviceSynchronize(), operation="hipDeviceSynchronize"
        )
        return int(buffer.value)


_DEFAULT_RUNTIME = HipRuntime()


def allocate_uncached(size: int) -> int:
    """Allocate and zero uncached HIP device memory."""

    return _DEFAULT_RUNTIME.allocate_uncached(size)
