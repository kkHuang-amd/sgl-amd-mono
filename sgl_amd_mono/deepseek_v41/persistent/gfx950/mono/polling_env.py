# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/mono/polling_env.py
"""``MONO_MONO_POLL_SLEEP_UNITS``: its name, its values and their parse, read
from no environment. ``sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.polling`` reads this process's value once,
at import; ``Config`` decides the value a model runner's entrypoint sets
before anything imports it, so it needs the name without the read."""

# without concurrent KV copies (the evidence in ``polling`` is about them only)
DEFAULT = 4
