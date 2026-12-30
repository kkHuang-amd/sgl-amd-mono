# SPDX-License-Identifier: Apache-2.0
"""Shared FlyDSL runtime cache helpers."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Generator
from pathlib import Path


def ensure_writable_flydsl_cache() -> None:
    """Point FlyDSL at a writable cache (AITER sets a read-only one)."""
    cache_dir = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cache_dir and os.access(cache_dir, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


@contextlib.contextmanager
def flydsl_cache(folder: Path) -> Generator[None, None, None]:
    """Inside: FlyDSL's builds go to ``folder`` alone. For one thread at a time."""
    old = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(folder)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("FLYDSL_RUNTIME_CACHE_DIR", None)
        else:
            os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = old
