# SPDX-License-Identifier: Apache-2.0
"""The launches of DeepSeek-V4.1's persistent path against SGLang's ops, at the one TP size it serves.

Each ``deepseek_v41_persistent/check_*.py`` under torchrun on four GPUs: K1 and K2 of the index layers, the verify head
and the draft's head with its sampled block, the index rows' exchange and the Engram rows."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

TP = 4
CHECKS = Path(__file__).with_name("deepseek_v41_persistent")
# the PR test's widths: a verify step of 1, 2, 4 and 8 requests
QUICK_WIDTHS = "6,12,24,48"


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return torch.cuda.device_count() if arch == "gfx950" else 0


def _widths() -> tuple:
    return ("--widths", QUICK_WIDTHS) if os.environ.get("MONO_CI_QUICK_KERNELS") else ()


@unittest.skipIf(_gfx950_gpus() < TP, f"needs {TP} gfx950 GPUs")
class TestPersistentDeepseekV41Kernels(CustomTestCase):
    def _check(self, module: str, *args: str) -> None:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={TP}",
            "--master-port=29644",
            str(CHECKS / f"{module}.py"),
            *args,
        ]
        result = subprocess.run(cmd, timeout=1800)
        self.assertEqual(result.returncode, 0, module)

    def test_k1(self):
        self._check("check_k1", "--trials", "2", "--shuffled", *_widths())

    def test_k2(self):
        self._check("check_k2", "--replays", "100", "--shuffled", *_widths())

    def test_k2_as_served(self):
        served = ("--shuffled", "--isel", "--served")
        self._check("check_k2", "--replays", "100", *served, *_widths())

    def test_verify_head(self):
        self._check("check_head", "--trials", "10")

    def test_index_exchange(self):
        self._check("check_index_exchange")

    def test_sampled_markov_block(self):
        self._check("check_markov", "--replays", "20")

    def test_engram_rows(self):
        self._check("check_engram_rows")


if __name__ == "__main__":
    unittest.main()
