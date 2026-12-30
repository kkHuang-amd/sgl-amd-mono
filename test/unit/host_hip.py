# SPDX-License-Identifier: Apache-2.0
"""The verify head's own HIP source (``gfx950/head/head.hip``) run on the CPU: a workgroup's
threads are fibers, a rank is a thread, the peer buffers are shared memory. The kernels' text is
compiled as it is, but for the instructions of its two packet copies."""

import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

CLANG = shutil.which("clang++") or "/opt/rocm/llvm/bin/clang++"

SHIM = r"""
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <csetjmp>
#include <emmintrin.h>
#include <functional>
#include <thread>
#include <ucontext.h>
#include <vector>
#define __device__
#define __global__ static
#define __launch_bounds__(n)
#define __shared__ static thread_local
using std::max;
using std::min;
struct int3_ { int x, y, z; };
struct uint2 { uint32_t x, y; };
struct float4 { float x, y, z, w; };
static thread_local int3_ threadIdx, blockIdx, gridDim;
static inline float __uint_as_float(uint32_t v) { float f; memcpy(&f, &v, 4); return f; }
static inline float __int_as_float(int v) { float f; memcpy(&f, &v, 4); return f; }
static inline uint32_t __float_as_uint(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
static inline int __float_as_int(float v) { int u; memcpy(&u, &v, 4); return u; }
static inline uint32_t __umulhi(uint32_t a, uint32_t b) { return uint32_t((uint64_t(a) * b) >> 32); }
#define __expf expf
#define __logf logf
#define __builtin_amdgcn_s_sleep(n) std::this_thread::yield()
static uint64_t ticks_() { return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count() / 10; }
#define __builtin_amdgcn_s_memrealtime() ticks_()

// a workgroup: every thread runs to its next __syncthreads, then the next one goes on
constexpr int STACK = 64 * 1024;
struct Fibers {
    std::vector<char> stacks;
    std::vector<ucontext_t> first;
    std::vector<jmp_buf *> at;
    jmp_buf home;
    std::function<void()> body;
    int n = 0, now = 0;
    std::vector<char> done;
};
static thread_local Fibers F;
static void enter_() {
    F.body();
    F.done[F.now] = 1;
    _longjmp(F.home, 1);
}
static void __syncthreads() {
    const int me = F.now;
    if (!_setjmp(*F.at[me])) _longjmp(F.home, 1);
    threadIdx.x = me;
}
static void block_(int n, std::function<void()> body) {
    if (int(F.at.size()) < n) {
        for (int i = int(F.at.size()); i < n; ++i) F.at.push_back(new jmp_buf[1]);
        F.stacks.resize(size_t(n) * STACK);
        F.first.resize(n);
    }
    F.body = body, F.done.assign(n, 0);
    ucontext_t back;
    for (bool start = true, left = true; left; start = false) {
        left = false;
        for (volatile int i = 0; i < n; i = i + 1) {
            if (F.done[i]) continue;
            F.now = i, threadIdx.x = i;
            if (!_setjmp(F.home)) {
                if (start) {
                    getcontext(&F.first[i]);
                    F.first[i].uc_stack.ss_sp = F.stacks.data() + size_t(i) * STACK;
                    F.first[i].uc_stack.ss_size = STACK;
                    F.first[i].uc_link = nullptr;
                    makecontext(&F.first[i], enter_, 0);
                    swapcontext(&back, &F.first[i]);
                } else {
                    _longjmp(*F.at[i], 1);
                }
            }
            if (!F.done[i]) left = true;
        }
    }
}
"""

MAIN = r"""
struct Rank {
    const void *target; int64_t target_stride; int64_t target_bf16, col0, start, width, vocab;
    const float *draft; int64_t draft_padded, gamma;
    const int64_t *cand; int64_t slots;
    const float *temps, *sim_temps; const int64_t *sim_len; const int *sim_seed;
    const int64_t *key, *offset, *seq_lens, *verify_lens; const int *gate;
    int64_t *correct, *bonus, *new_seq, *tokens; int *cap_trim, *commit, *gated, *block, *calls;
};
extern "C" int64_t exchange_bytes() { return 2 * ROUND_PACKETS * 16; }
extern "C" void run_head(const Rank *ranks, int64_t tp, int64_t bs, void **recv) {
    std::vector<std::thread> group;
    for (int r = 0; r < tp; ++r) group.emplace_back([=] {
        const Rank &a = ranks[r];
        Params p{};
        p.target = a.target, p.target_stride = a.target_stride, p.target_bf16 = int(a.target_bf16);
        p.col0 = int(a.col0), p.start = int(a.start), p.width = int(a.width), p.vocab = int(a.vocab);
        p.draft = a.draft, p.draft_addr = nullptr, p.draft_padded = a.draft_padded, p.gamma = int(a.gamma);
        p.cand = a.cand, p.cand_stride = a.slots, p.slots = int(a.slots);
        p.temps = a.temps, p.sim_temps = a.sim_temps, p.sim_len = a.sim_len, p.sim_seed = a.sim_seed;
        p.key = a.key, p.offset = a.offset, p.seq_lens = a.seq_lens, p.seq_lens_i64 = 1;
        p.verify_lens = a.verify_lens, p.gate = a.gate;
        p.bs = int(bs), p.nchunk = (p.width + CHUNK - 1) / CHUNK, p.rank = r, p.tp = int(tp);
        std::vector<float> part(size_t(bs) * p.slots * p.nchunk * PART), state(MAX_BS * STATE), race(size_t(bs) * p.nchunk * 2);
        p.part = part.data(), p.state = state.data(), p.race = race.data();
        p.correct_out = a.correct, p.bonus_out = a.bonus, p.new_seq_out = a.new_seq, p.out_tokens = a.tokens;
        p.out_tokens_stride = a.slots, p.cap_trim_out = a.cap_trim, p.commit_out = a.commit;
        p.gated_out = a.gated, p.block_out = a.block, p.calls = a.calls, p.deadline_ticks = 6000000000ull;
        for (int q = 0; q < tp; ++q) p.recv[q] = recv[q];
        // the launches of verify_head(), in its order
        for (int y = 0; y < bs * p.slots; ++y) for (int x = 0; x < p.nchunk; ++x) {
            blockIdx = {x, y, 0}; block_(SCAN_THREADS, [&] { head_scan_kernel(p); }); }
        for (int x = 0; x < bs; ++x) { blockIdx = {x, 0, 0}; block_(VERDICT_THREADS, [&] { head_verdict_kernel(p); }); }
        if (!p.sim_len) for (int y = 0; y < bs; ++y) for (int x = 0; x < p.nchunk; ++x) {
            blockIdx = {x, y, 0}; block_(SCAN_THREADS, [&] { head_race_kernel(p); }); }
        for (int x = 0; x < bs; ++x) { blockIdx = {x, 0, 0}; block_(64, [&] { head_finish_kernel(p); }); }
    });
    for (auto &t : group) t.join();
}
"""


def source(path):
    text = Path(path).read_text()
    first = text.index("using bfloat16 = __bf16;")
    last = text.index("// The simulated-accept head in one launch")
    body = text[first:last]
    # the two packet copies: one 16-byte instruction there, one here (a compiler may split a plain
    # vector load, and a packet's tag then speaks for words of the call before)
    body, n = re.subn(
        r'asm volatile\("global_store_dwordx4.*?;\n',
        r'asm volatile("vmovdqa %1, %0" : "=m"(*(__m128i *)ptr) : "x"((__m128i)val) : "memory");'
        + "\n",
        body,
        flags=re.S,
    )
    body, m = re.subn(
        r'asm volatile\("global_load_dwordx4 %0, %1, off sc0 sc1 nt\\n\\ts_waitcnt.*?;\n',
        r'{ __m128i got; asm volatile("vmovdqa %1, %0" : "=x"(got) : "m"(*(const __m128i *)ptr) : "memory"); val = (uint32x4)got; }'
        + "\n",
        body,
        flags=re.S,
    )
    assert (n, m) == (1, 1), (n, m)
    # setjmp's home is per fiber switch; nothing else of the text is touched
    return "#include <atomic>\n" + SHIM + "\nnamespace {\n" + body + "\n}\n" + MAIN


def build(path):
    text = source(path)
    folder = Path(tempfile.gettempdir()) / (
        "host_head_" + hashlib.sha256(text.encode()).hexdigest()[:16]
    )
    lib = folder / "head.so"
    if not lib.exists():
        folder.mkdir(exist_ok=True)
        (folder / "head.cpp").write_text(text)
        made = folder / f"head.{os.getpid()}.so"
        subprocess.run(
            [CLANG, "-std=c++17", "-O2", "-mavx", "-ffp-contract=off", "-U_FORTIFY_SOURCE", "-shared", "-fPIC", "-w",
             str(folder / "head.cpp"), "-o", str(made), "-lpthread", "-lm"], check=True)  # fmt: skip
        made.rename(lib)
    return ctypes.CDLL(str(lib))


FIELDS = (
    "target target_stride target_bf16 col0 start width vocab draft draft_padded gamma cand slots temps sim_temps "
    "sim_len sim_seed key offset seq_lens verify_lens gate correct bonus new_seq tokens cap_trim commit gated block calls"
).split()


class Rank(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int64) for n in FIELDS]


class Head:
    """Every rank's head: ``run`` takes one dict a rank of tensors and numbers, as FIELDS."""

    def __init__(self, path, tp):
        self.lib, self.tp = build(path), tp
        self.lib.exchange_bytes.restype = ctypes.c_int64
        n = self.lib.exchange_bytes()
        self.boxes = [torch.zeros(n // 8 + 2, dtype=torch.int64) for _ in range(tp)]
        at = [(b.data_ptr() + 15) // 16 * 16 for b in self.boxes]
        self.recv = (ctypes.c_void_p * tp)(*at)
        # the calls of each request so far, as on a server: they tag the packets
        self.calls = [torch.zeros(64, dtype=torch.int32) for _ in range(tp)]

    def run(self, ranks, bs):
        made = (Rank * self.tp)()
        for r, given in zip(made, ranks):
            assert set(given) == set(FIELDS), set(given) ^ set(FIELDS)
            for k, v in given.items():
                setattr(
                    r,
                    k,
                    0
                    if v is None
                    else v.data_ptr()
                    if isinstance(v, torch.Tensor)
                    else int(v),
                )
        self.lib.run_head(made, ctypes.c_int64(self.tp), ctypes.c_int64(bs), self.recv)
