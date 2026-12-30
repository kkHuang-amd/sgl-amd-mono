# SPDX-License-Identifier: Apache-2.0
"""Triton kernels run on the CPU from their own source, one program after another, in torch
arithmetic: for tests of what a kernel computes, not of how fast. Only the operations the
kernels under test use; float32 stays float32, a uint32 is held in an int64."""

import ast
import itertools
from pathlib import Path
from types import SimpleNamespace

import torch

U32 = "uint32"


class V(torch.Tensor):
    """A Triton value: a tensor whose ``to`` takes Triton's types and ``bitcast``."""

    def to(self, dtype, bitcast=False):
        x = self.as_subclass(torch.Tensor)
        if dtype is U32:
            return (x.long() & 0xFFFFFFFF).as_subclass(V)
        return (x.view(dtype) if bitcast else x.type(dtype)).as_subclass(V)


def val(x, like=None):
    if isinstance(x, V):
        return x
    if isinstance(x, torch.Tensor):
        return x.as_subclass(V)
    if isinstance(x, bool):
        return torch.tensor(x).as_subclass(V)
    if isinstance(x, int):
        return torch.tensor(
            x, dtype=torch.int64 if abs(x) >= 2**31 else torch.int32
        ).as_subclass(V)
    return torch.tensor(x, dtype=torch.float32).as_subclass(V)


class Ptr:
    def __init__(self, buf, at=0):
        self.buf, self.at = buf, at

    def __add__(self, n):
        return Ptr(self.buf, self.at + (n.long() if isinstance(n, torch.Tensor) else n))

    def __sub__(self, n):
        return self + -n


def pointer(t):
    """A kernel's tensor argument: its storage from its first element on, whatever its strides."""
    n = t.untyped_storage().nbytes() // t.element_size() - t.storage_offset()
    return Ptr(t.as_strided((n,), (1,)))


def load(p, mask=None, other=0):
    at = torch.as_tensor(p.at).long()
    if mask is None:
        return p.buf[at].clone().as_subclass(V)
    mask = torch.as_tensor(mask).as_subclass(torch.Tensor)
    at, mask = torch.broadcast_tensors(at.as_subclass(torch.Tensor), mask)
    out = torch.full(at.shape, other, dtype=p.buf.dtype)
    out[mask] = p.buf[at[mask]]
    return out.as_subclass(V)


def store(p, value, mask=None):
    at = torch.as_tensor(p.at).long().as_subclass(torch.Tensor)
    value = val(value).as_subclass(torch.Tensor)
    at, value = torch.broadcast_tensors(at, value)
    if mask is not None:
        keep = torch.broadcast_to(
            torch.as_tensor(mask).as_subclass(torch.Tensor), at.shape
        )
        at, value = at[keep], value[keep]
    p.buf[at] = value.type(p.buf.dtype)


def philox(key, c0, c1, c2, c3):
    m = 0xFFFFFFFF
    key = int(key)
    k0, k1 = key & m, key >> 32 & m
    c = [
        torch.as_tensor(x).long().as_subclass(torch.Tensor) & m
        for x in (c0, c1, c2, c3)
    ]

    # 32 x 32 bit products in two halves: an int64 would overflow
    def mul(a, x):
        lo, hi = a * (x & 0xFFFF), a * (x >> 16)
        low = lo + ((hi & 0xFFFF) << 16)
        return low & m, (hi >> 16) + (low >> 32)

    for _ in range(10):
        l0, h0 = mul(0xD2511F53, c[0])
        l1, h1 = mul(0xCD9E8D57, c[2])
        c = [h1 ^ c[1] ^ k0, l1, h0 ^ c[3] ^ k1, l0]
        k0, k1 = (k0 + 0x9E3779B9) & m, (k1 + 0xBB67AE85) & m
    return tuple(x.as_subclass(V) for x in c)


def uint_to_uniform_float(x):
    x = x.as_subclass(torch.Tensor)
    x = torch.where(x >= 2**31, 2**32 - 1 - x, x)
    return (x.float() * 4.6566127342e-10).as_subclass(V)


def rand(seed, offsets):
    zero = torch.zeros((), dtype=torch.int64)
    return uint_to_uniform_float(
        philox(int(seed) & 0xFFFFFFFF, offsets, zero, zero, zero)[0]
    )


def _axis(fn):
    def run(x, axis=0):
        return fn(val(x), axis)

    return run


_program = [()]


def program_id(axis):
    return val(int(_program[0][axis]))


def _two(fn):
    def run(a, b):
        a, b = val(a), val(b)
        if a.is_floating_point() != b.is_floating_point():
            a, b = a.float(), b.float()
        return fn(a, b)

    return run


tl = SimpleNamespace(
    float32=torch.float32, bfloat16=torch.bfloat16, int32=torch.int32, int64=torch.int64, uint32=U32,
    constexpr=lambda x: x,
    program_id=program_id, load=load, store=store, philox=philox,
    uint_to_uniform_float=uint_to_uniform_float, rand=rand,
    arange=lambda a, b: torch.arange(a, b, dtype=torch.int32).as_subclass(V),
    zeros=lambda shape, dtype: torch.zeros(tuple(shape), dtype=dtype).as_subclass(V),
    full=lambda shape, x, dtype: torch.full(tuple(shape), x, dtype=dtype).as_subclass(V),
    where=lambda c, a, b: torch.where(val(c), val(a), val(b)),
    maximum=_two(torch.maximum), minimum=_two(torch.minimum),
    max=_axis(lambda x, d: x.amax(d)), min=_axis(lambda x, d: x.amin(d)), sum=_axis(lambda x, d: x.sum(d, dtype=x.dtype)),
    exp=lambda x: torch.exp(val(x)), log=lambda x: torch.log(val(x)),
    interleave=lambda a, b: torch.stack((a, b), -1).reshape(-1).as_subclass(V),
    static_range=range, debug_barrier=lambda: None,
)  # fmt: skip


class Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args, **kwargs):  # called from another kernel
        return self.fn(*args, **kwargs)

    def __getitem__(self, grid):
        grid = grid if isinstance(grid, tuple) else (grid,)

        def launch(*args, num_warps=None, **kwargs):
            wrap = lambda x: pointer(x) if isinstance(x, torch.Tensor) else x
            args, kwargs = (
                [wrap(a) for a in args],
                {k: wrap(v) for k, v in kwargs.items()},
            )
            for at in itertools.product(*(range(int(n)) for n in grid)):
                _program[0] = at
                self.fn(*args, **kwargs)

        return launch


triton = SimpleNamespace(
    jit=Kernel,
    cdiv=lambda a, b: -(-a // b),
    next_power_of_2=lambda n: 1 << (int(n) - 1).bit_length(),
)
libdevice = SimpleNamespace(log1p=torch.log1p)


def module(path, only=None, **names):
    """The functions and constants of a kernel's source file, on this machine: its imports
    are left out, ``names`` stand for what they bring; ``only``: the definitions wanted."""
    tree = ast.parse(Path(path).read_text())
    keep = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            continue
        name = getattr(n, "name", None)
        if only is not None and name is None and not isinstance(n, ast.Assign):
            continue
        if (
            only is not None
            and isinstance(n, ast.Assign)
            and n.targets[0].__dict__.get("id") not in only
        ):
            continue
        if only is not None and name is not None and name not in only:
            continue
        keep.append(n)
    tree.body = keep
    space = dict(
        torch=torch,
        triton=triton,
        tl=tl,
        libdevice=libdevice,
        __name__="on_the_host",
        **names,
    )
    from typing import Callable, List, Optional

    space.update(Callable=Callable, Optional=Optional, List=List)
    exec(compile(tree, str(path), "exec"), space)
    return SimpleNamespace(**space)
