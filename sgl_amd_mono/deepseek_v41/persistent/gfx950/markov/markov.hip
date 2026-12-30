// SPDX-License-Identifier: Apache-2.0
// Adapted from AKLR (https://github.com/AMD-AGI/AKLR, MIT, Copyright (C) 2025-2026 Advanced Micro Devices, Inc.).
// A sampled DSpark draft's Markov step on this rank's vocab shard as SGLang's MarkovSampleStep: the bias GEMV, the
// Philox Gumbel-max scores and the shard's bests (step), then the ranks' bests swapped through peer buffers (finish).
#include <climits>
#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

#ifndef C10_HIP_KERNEL_LAUNCH_CHECK
#define C10_HIP_KERNEL_LAUNCH_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()
#endif

namespace {

using bfloat16 = __bf16;
using uint32x4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr int DIM           = 256;
constexpr int THREADS       = 256;
constexpr int ROW_LANES     = 16; // a vocab row's DIM by 16 lanes, 16 values each
constexpr int ROWS_PER_PASS = THREADS / ROW_LANES;
constexpr int PASSES        = 4;
constexpr int BLOCK_ROWS    = ROWS_PER_PASS * PASSES;
constexpr int FINISH        = 512;
constexpr int MAX_SEQ       = 4;
constexpr int MAX_TP        = 8;
constexpr int SLOTS         = 16; // a sequence's packets: two halves by call parity, a rank's slot in each
// the exchange buffer: every sequence's slots, 16 B each (markov.py's EXCHANGE_BYTES)

struct Params {
    const bfloat16 *logits; // this step's base logits, sequence s's row at logits + s * logits_stride
    int64_t         logits_stride;
    const bfloat16 *embed; // markov_w1 [vocab, DIM]
    const bfloat16 *head;  // this rank's markov_w2 rows [width, DIM]
    const int64_t  *anchor; // sequence s's at anchor[s * anchor_stride]
    int64_t         anchor_stride;
    float          *step_logits; // sequence s's row of this step at + s * sl_stride (null: none kept)
    int64_t         sl_stride;
    const float    *temps; // [nseq]
    const int64_t  *offset;
    uint32_t        key_lo, key_hi;
    int             vocab_start, width, padded, step, nseq, blocks, rank, tp, bump_offset;
    float          *part; // [nseq, blocks, 2]
    int64_t        *out;  // sequence s's token of this step at out[s * out_stride + step]
    int64_t         out_stride;
    int64_t        *tok;   // [nseq] the previous step's token
    int            *calls; // [nseq]
    void           *recv[MAX_TP];
    uint64_t        deadline_ticks;
};

__device__ inline void keep_best(float &v, int &i, float v2, int i2) {
    if (v2 > v || (v2 == v && i2 < i)) {
        v = v2, i = i2;
    }
}

__device__ inline float round_bf16(float x) { return static_cast<float>(static_cast<bfloat16>(x)); }

__device__ inline void load16f(const bfloat16 *src, float (&v)[16]) {
    bfloat16 b[16];
    *reinterpret_cast<uint4 *>(b)     = *reinterpret_cast<const uint4 *>(src);
    *reinterpret_cast<uint4 *>(b + 8) = *reinterpret_cast<const uint4 *>(src + 8);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = static_cast<float>(b[i]);
    }
}

// MH16: a lane's second uint4 is in the next 128-element plane.
#ifdef DSV41_MH16
__device__ inline void load16plane(const bfloat16 *src, float (&v)[16]) {
    bfloat16 b[16];
    *reinterpret_cast<uint4 *>(b)     = *reinterpret_cast<const uint4 *>(src);
    *reinterpret_cast<uint4 *>(b + 8) = *reinterpret_cast<const uint4 *>(src + 128);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = static_cast<float>(b[i]);
    }
}

#endif

template <int WIDTH> __device__ inline float lane_sum(float v) {
#pragma unroll
    for (int m = WIDTH / 2; m > 0; m /= 2) {
        v += __shfl_xor(v, m, WIDTH);
    }
    return v;
}

// Philox4x32-10 (tl.philox's): the word k of the four
__device__ inline uint32_t philox_word(uint32_t k0, uint32_t k1, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                       int k) {
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t a0 = c0, a2 = c2;
        c0 = __umulhi(0xCD9E8D57u, a2) ^ c1 ^ k0;
        c2 = __umulhi(0xD2511F53u, a0) ^ c3 ^ k1;
        c1 = 0xCD9E8D57u * a2;
        c3 = 0xD2511F53u * a0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return k == 0 ? c0 : k == 1 ? c1 : k == 2 ? c2 : c3;
}

__device__ inline float gumbel_key(float t, uint32_t key_lo, uint32_t key_hi, int vocab_start, int seq, int step,
                                   uint32_t offset, int v, float value) {
    float key = value;
    if (t != 0.0f) {
        const uint32_t g = static_cast<uint32_t>(vocab_start + v);
        const uint32_t w = philox_word(key_lo, key_hi, g >> 2, static_cast<uint32_t>(seq), static_cast<uint32_t>(step),
                                       offset, static_cast<int>(g & 3u));
        const float    u = (static_cast<float>(w) + 0.5f) * 2.3283064365386963e-10f;
        key              = value / t - logf(-log1pf(-u));
    }
    return key != key ? INFINITY : key;
}

__device__ inline float select_key(const Params &p, int seq, int v, float value) {
    return gumbel_key(p.temps[seq], p.key_lo, p.key_hi, p.vocab_start, seq, p.step,
                      static_cast<uint32_t>(p.offset[0]), v, value);
}

__device__ inline void store_nt(uint32x4 *ptr, uint32x4 val) {
    asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1 nt\n\ts_nop 1" ::"v"(ptr), "v"(val) : "memory");
}

__device__ inline uint32x4 load_nt(const uint32x4 *ptr) {
    uint32x4 val;
    asm volatile("global_load_dwordx4 %0, %1, off sc0 sc1 nt\n\ts_waitcnt vmcnt(0)" : "=v"(val) : "v"(ptr) : "memory");
    return val;
}

// a peer's packet of this call; past the deadline the launch traps, stopping this rank's step
__device__ inline uint32x4 poll_tag(const uint32x4 *src, uint32_t tag, uint64_t deadline) {
    uint64_t t0 = 0;
    for (int n = 1;; ++n) {
        const uint32x4 pk = load_nt(src);
        if (pk.w == tag) {
            return pk;
        }
        __builtin_amdgcn_s_sleep(2);
        if (n % 1024 == 0) {
            const uint64_t now = __builtin_amdgcn_s_memrealtime();
            if (t0 == 0) {
                t0 = now;
            } else if (now - t0 > deadline) {
                __builtin_trap();
            }
        }
    }
}

// a block BLOCK_ROWS rows of the shard, held in registers, against every sequence in turn
__global__ __launch_bounds__(THREADS) void markov_sample_step_kernel(const Params p) {
    __shared__ float sv[BLOCK_ROWS];
    const int        lane = threadIdx.x % ROW_LANES, grp = threadIdx.x / ROW_LANES;
    float            e[16], h[PASSES][16];
    const auto prev_of = [&](int seq) { return p.step == 0 ? p.anchor[seq * p.anchor_stride] : p.tok[seq]; };
    load16f(p.embed + prev_of(0) * DIM + lane * 16, e);
#pragma unroll
    for (int ps = 0; ps < PASSES; ++ps) {
        const int v = blockIdx.x * BLOCK_ROWS + ps * ROWS_PER_PASS + grp;
        if (v < p.width) {
            load16f(p.head + static_cast<int64_t>(v) * DIM + lane * 16, h[ps]);
        }
    }
    for (int seq = 0; seq < p.nseq; ++seq) {
        if (seq > 0) {
            load16f(p.embed + prev_of(seq) * DIM + lane * 16, e);
        }
#pragma unroll
        for (int ps = 0; ps < PASSES; ++ps) {
            const int v   = blockIdx.x * BLOCK_ROWS + ps * ROWS_PER_PASS + grp;
            float     dot = 0.0f;
            if (v < p.width) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dot += e[i] * h[ps][i];
                }
            }
            dot = lane_sum<ROW_LANES>(dot);
            if (lane == 0) {
                sv[ps * ROWS_PER_PASS + grp] = dot;
            }
        }
        __syncthreads();
        // the first wave: a row a lane
        if (threadIdx.x < BLOCK_ROWS) {
            const int v    = blockIdx.x * BLOCK_ROWS + threadIdx.x;
            float     best = -INFINITY;
            int       bi   = INT_MAX;
            if (v < p.padded) {
                const float bias  = v < p.width ? round_bf16(sv[threadIdx.x]) : 0.0f;
                const float value = static_cast<float>(p.logits[seq * p.logits_stride + v]) + bias;
                if (p.step_logits != nullptr) {
                    p.step_logits[seq * p.sl_stride + v] = value;
                }
                if (v < p.width) {
                    best = select_key(p, seq, v, value);
                    bi   = v;
                }
            }
#pragma unroll
            for (int m = BLOCK_ROWS / 2; m > 0; m /= 2) {
                keep_best(best, bi, __shfl_xor(best, m, BLOCK_ROWS), __shfl_xor(bi, m, BLOCK_ROWS));
            }
            if (threadIdx.x == 0) {
                float *part = p.part + 2 * (static_cast<int64_t>(seq) * p.blocks + blockIdx.x);
                part[0]     = best;
                part[1]     = __int_as_float(bi);
            }
        }
        __syncthreads(); // sv free for the next sequence
    }
}

// a block a sequence: the shard's best, then the ranks' swapped
__global__ __launch_bounds__(FINISH) void markov_sample_finish_kernel(const Params p) {
    __shared__ float sv[FINISH];
    __shared__ int   si[FINISH];
    const int        seq  = blockIdx.x;
    const float     *part = p.part + 2 * static_cast<int64_t>(seq) * p.blocks;
    float            best = -INFINITY;
    int              bi   = INT_MAX;
    for (int b = threadIdx.x; b < p.blocks; b += FINISH) {
        keep_best(best, bi, part[2 * b], __float_as_int(part[2 * b + 1]));
    }
    sv[threadIdx.x] = best, si[threadIdx.x] = bi;
    __syncthreads();
    for (int half = FINISH / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            keep_best(sv[threadIdx.x], si[threadIdx.x], sv[threadIdx.x + half], si[threadIdx.x + half]);
        }
        __syncthreads();
    }
    if (threadIdx.x != 0) {
        return;
    }
    uint32_t call = static_cast<uint32_t>(p.calls[seq]) + 1;
    call          = call ? call : 1;
    const auto slot = [&](int src) { return seq * SLOTS + static_cast<int>(call % 2) * 8 + src; };
    const uint32x4 mine{__builtin_bit_cast(uint32_t, sv[0]), static_cast<uint32_t>(si[0] + p.vocab_start), 0, call};
    for (int r = 0; r < p.tp; ++r) {
        store_nt(static_cast<uint32x4 *>(p.recv[r]) + slot(p.rank), mine);
    }
    float   top = -INFINITY;
    int64_t tok = INT_MAX;
    for (int r = 0; r < p.tp; ++r) { // the best key, the lowest index (rank) on ties
        const uint32x4 pk = poll_tag(static_cast<const uint32x4 *>(p.recv[p.rank]) + slot(r), call, p.deadline_ticks);
        const float    v  = __builtin_bit_cast(float, pk.x);
        if (r == 0 || v > top) {
            top = v, tok = static_cast<int64_t>(pk.y);
        }
    }
    p.out[seq * p.out_stride + p.step] = tok;
    p.tok[seq]                         = tok;
    p.calls[seq]                       = static_cast<int>(call);
    if (p.bump_offset && seq == 0) { // the block's last step: every step kernel read the counter
        const_cast<int64_t *>(p.offset)[0] += 1;
    }
}

// Every step of the block in one launch: a CTA holds ROWS_PER_PASS * PASSES_ rows of the shard (W2 in registers for
// every step), publishes its bests a step as a tagged packet; every CTA reduces all packets (the shard's best), CTA 0
// puts it to every rank and every CTA reduces the ranks' alike, so every CTA knows the step's token. The per-row
// arithmetic and the picks (largest key, then lowest index; lowest rank on ties) are the two-launch steps'.
constexpr int BLK_THREADS = 256;
constexpr int BLK_WAVES   = BLK_THREADS / 64;
constexpr int MAX_GAMMA   = 8;

struct BlockParams {
    const bfloat16 *logits; // base logits, sequence s step j at logits + s * lg_seq + j * lg_step
    int64_t         lg_seq, lg_step;
    const bfloat16 *embed;
    const bfloat16 *head;
    const int64_t  *anchor;
    int64_t         anchor_stride;
    float          *step_logits; // null: none kept
    int64_t         sl_seq, sl_step;
    const float    *temps;
    int64_t        *offset;
    uint32_t        key_lo, key_hi;
    int             vocab_start, width, padded, gamma, nseq, ctas, rank, tp, bump_offset;
    uint32x4       *packets; // [2][MAX_SEQ][ctas] by call parity
    int64_t        *out;     // sequence s's step j token at out[s * out_stride + j]
    int64_t         out_stride;
    int64_t        *tok;
    int            *calls;
    void           *recv[MAX_TP];
    uint64_t        deadline_ticks;
};

// lane 0 of each 16-lane row: lane_sum<16>'s value (xor m == rotate m for the lanes lane 0 reads), by DPP row rotates
__device__ inline float row16_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x128, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x124, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x122, 0xF, 0xF, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x121, 0xF, 0xF, false));
    return v;
}

__device__ inline uint32_t next_call(uint32_t c) {
    c += 1;
    return c ? c : 1;
}

__device__ inline void wave_best(float &v, int &i) {
#pragma unroll
    for (int m = 32; m > 0; m /= 2) {
        keep_best(v, i, __shfl_xor(v, m, 64), __shfl_xor(i, m, 64));
    }
}

template <int PASSES_> __global__ __launch_bounds__(BLK_THREADS) void markov_sample_block_kernel(const BlockParams p) {
    constexpr int ROWS = ROWS_PER_PASS * PASSES_;
    static_assert(ROWS <= BLK_THREADS, "a row a thread for the scores");
    constexpr int HALVES     = BLK_THREADS / ROWS;
    constexpr int WAVES_ROWS = ROWS / 64;
    __shared__ float    slg[MAX_SEQ * MAX_GAMMA][ROWS]; // the base logits of every step, landed at the start
    __shared__ float    sg[MAX_SEQ * MAX_GAMMA][ROWS];  // log(-log1p(-u)) of every step (the noise needs no token)
    __shared__ float    sv[MAX_SEQ][ROWS];
    __shared__ float    wv[MAX_SEQ][BLK_WAVES];
    __shared__ int      wi[MAX_SEQ][BLK_WAVES];
    __shared__ float    rv[MAX_SEQ][MAX_TP];
    __shared__ int      ri[MAX_SEQ][MAX_TP];
    __shared__ int64_t  stok[MAX_SEQ];
    __shared__ uint32_t scall[MAX_SEQ];
    const int           tid = threadIdx.x, lane = tid % ROW_LANES, grp = tid / ROW_LANES;
    const int           wave = tid / 64, wl = tid % 64;
    const int           row0 = blockIdx.x * ROWS;
    const int           nseq = p.nseq;
    uint4               h[PASSES_][2];
#pragma unroll
    for (int ps = 0; ps < PASSES_; ++ps) {
        const int v = row0 + ps * ROWS_PER_PASS + grp;
        if (v < p.width) {
#ifdef DSV41_MH16
            const uint4 *src = reinterpret_cast<const uint4 *>(p.head + static_cast<int64_t>(v) * DIM + lane * 8);
            h[ps][0] = src[0], h[ps][1] = src[16];
#else
            const uint4 *src = reinterpret_cast<const uint4 *>(p.head + static_cast<int64_t>(v) * DIM + lane * 16);
            h[ps][0] = src[0], h[ps][1] = src[1];
#endif
        } else {
            h[ps][0] = h[ps][1] = uint4{0, 0, 0, 0};
        }
    }
    if (tid < ROWS && row0 + tid < p.padded) {
        for (int seq = 0; seq < nseq; ++seq) {
            for (int s = 0; s < p.gamma; ++s) {
                slg[seq * MAX_GAMMA + s][tid] = static_cast<float>(p.logits[seq * p.lg_seq + s * p.lg_step + row0 + tid]);
            }
        }
    }
    if (tid < nseq) {
        stok[tid]  = p.anchor[tid * p.anchor_stride];
        scall[tid] = static_cast<uint32_t>(p.calls[tid]);
    }
    const uint32_t off = static_cast<uint32_t>(p.offset[0]);
    for (int k = tid; k < nseq * p.gamma * ROWS; k += BLK_THREADS) {
        const int r = k % ROWS, js = k / ROWS, seq = js / p.gamma, s = js % p.gamma, v = row0 + r;
        if (v < p.width && p.temps[seq] != 0.0f) {
            const uint32_t g = static_cast<uint32_t>(p.vocab_start + v);
            const uint32_t w = philox_word(p.key_lo, p.key_hi, g >> 2, static_cast<uint32_t>(seq),
                                           static_cast<uint32_t>(s), off, static_cast<int>(g & 3u));
            const float    u = (static_cast<float>(w) + 0.5f) * 2.3283064365386963e-10f;
            sg[seq * MAX_GAMMA + s][r] = logf(-log1pf(-u));
        }
    }
    __syncthreads();
    for (int s = 0; s < p.gamma; ++s) {
        // every sequence's W1 row in flight at once (unconditional: a guarded load is waited on alone)
        float e[MAX_SEQ][16];
#pragma unroll
        for (int seq = 0; seq < MAX_SEQ; ++seq) {
#ifdef DSV41_MH16
            load16plane(p.embed + stok[seq < nseq ? seq : 0] * DIM + lane * 8, e[seq]);
#else
            load16f(p.embed + stok[seq < nseq ? seq : 0] * DIM + lane * 16, e[seq]);
#endif
        }
#pragma unroll
        for (int ps = 0; ps < PASSES_; ++ps) {
            bfloat16 hb[16];
            *reinterpret_cast<uint4 *>(hb)     = h[ps][0];
            *reinterpret_cast<uint4 *>(hb + 8) = h[ps][1];
#pragma unroll
            for (int seq = 0; seq < MAX_SEQ; ++seq) {
                if (seq < nseq) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        dot += e[seq][i] * static_cast<float>(hb[i]);
                    }
                    dot = row16_sum(dot);
                    if (lane == 0) {
                        sv[seq][ps * ROWS_PER_PASS + grp] = dot;
                    }
                }
            }
        }
        __syncthreads();
        // a row a thread, the sequences split over the CTA's thread halves (ROWS 128) or all on it (ROWS 256)
        for (int seq = tid / ROWS; seq < nseq; seq += HALVES) {
            const int r    = tid % ROWS, v = row0 + r;
            float     best = -INFINITY;
            int       bi   = INT_MAX;
            if (v < p.padded) {
                const float bias  = v < p.width ? round_bf16(sv[seq][r]) : 0.0f;
                const float value = slg[seq * MAX_GAMMA + s][r] + bias;
                if (p.step_logits != nullptr) {
                    p.step_logits[seq * p.sl_seq + s * p.sl_step + v] = value;
                }
                if (v < p.width) {
                    const float t   = p.temps[seq];
                    float       key = t != 0.0f ? value / t - sg[seq * MAX_GAMMA + s][r] : value;
                    best            = key != key ? INFINITY : key;
                    bi              = v;
                }
            }
            wave_best(best, bi);
            if (wl == 0) {
                wv[seq][wave % WAVES_ROWS] = best, wi[seq][wave % WAVES_ROWS] = bi;
            }
        }
        __syncthreads();
        if (tid < nseq) {
            const uint32_t call = next_call(scall[tid]);
            float          b    = wv[tid][0];
            int            i    = wi[tid][0];
#pragma unroll
            for (int w = 1; w < WAVES_ROWS; ++w) {
                keep_best(b, i, wv[tid][w], wi[tid][w]);
            }
            store_nt(p.packets + (static_cast<int64_t>(call % 2) * MAX_SEQ + tid) * p.ctas + blockIdx.x,
                     uint32x4{__builtin_bit_cast(uint32_t, b), static_cast<uint32_t>(i), 0, call});
        }
        // CTA q < nseq: sequence q's shard best from every CTA's packet, to every rank
        if (blockIdx.x < nseq) {
            const int       seq  = blockIdx.x;
            const uint32_t  call = next_call(scall[seq]);
            const uint32x4 *src  = p.packets + (static_cast<int64_t>(call % 2) * MAX_SEQ + seq) * p.ctas;
            float           b    = -INFINITY;
            int             i    = INT_MAX;
            for (int c = tid; c < p.ctas; c += BLK_THREADS) {
                const uint32x4 pk = poll_tag(src + c, call, p.deadline_ticks);
                keep_best(b, i, __builtin_bit_cast(float, pk.x), static_cast<int>(pk.y));
            }
            wave_best(b, i);
            __syncthreads(); // every wave read its sequence's wv before they are reused
            if (wl == 0) {
                wv[0][wave] = b, wi[0][wave] = i;
            }
            __syncthreads();
            if (tid == 0) {
#pragma unroll
                for (int w = 1; w < BLK_WAVES; ++w) {
                    keep_best(b, i, wv[0][w], wi[0][w]);
                }
                const uint32x4 mine{__builtin_bit_cast(uint32_t, b), static_cast<uint32_t>(i + p.vocab_start), 0,
                                    call};
                const int      slot = seq * SLOTS + static_cast<int>(call % 2) * 8 + p.rank;
                for (int r = 0; r < p.tp; ++r) {
                    store_nt(static_cast<uint32x4 *>(p.recv[r]) + slot, mine);
                }
            }
        }
        // every CTA: the ranks' bests of every sequence
        if (tid < nseq * p.tp) {
            const int      seq = tid / p.tp, r = tid % p.tp;
            const uint32_t call = next_call(scall[seq]);
            const int      slot = seq * SLOTS + static_cast<int>(call % 2) * 8 + r;
            const uint32x4 pk = poll_tag(static_cast<const uint32x4 *>(p.recv[p.rank]) + slot, call, p.deadline_ticks);
            rv[seq][r] = __builtin_bit_cast(float, pk.x), ri[seq][r] = static_cast<int>(pk.y);
        }
        __syncthreads();
        if (tid < nseq) {
            float   top = rv[tid][0];
            int64_t tk  = ri[tid][0];
            for (int r = 1; r < p.tp; ++r) { // the best key, the lowest rank on ties
                if (rv[tid][r] > top) {
                    top = rv[tid][r], tk = ri[tid][r];
                }
            }
            stok[tid]  = tk;
            scall[tid] = next_call(scall[tid]);
            if (blockIdx.x == 0) {
                p.out[tid * p.out_stride + s] = tk;
            }
        }
        __syncthreads();
    }
    if (blockIdx.x == 0 && tid < nseq) {
        p.tok[tid]   = stok[tid];
        p.calls[tid] = static_cast<int>(scall[tid]);
        if (p.bump_offset && tid == 0) { // every CTA read the counter before it put the last step's packet
            p.offset[0] += 1;
        }
    }
}

void check(const at::Tensor &t, const at::Tensor &ref, at::ScalarType dtype, const char *name) {
    TORCH_CHECK(t.device() == ref.device() && t.scalar_type() == dtype, name, " must be ", dtype, " on ",
                ref.device());
    TORCH_CHECK((t.stride(-1) == 1 || t.numel() == 1) && reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0, name,
                " must have unit inner stride");
}

// logits [nseq, padded] bf16 (this step's rows), embed [vocab, 256], head [width, 256] bf16, anchor / tok [nseq]
// int64, step_logits [nseq, >= padded] f32 rows or none, temps [nseq] f32, offset [1] int64, part [nseq, blocks, 2]
// f32 scratch, out int64 (sequence s's step token at s * out_stride + step), calls [nseq] int32, peers [tp] int64 on
// the host: every rank's exchange buffer
void markov_sample_step(const at::Tensor &logits, const at::Tensor &embed, const at::Tensor &head,
                        const at::Tensor &anchor, const std::optional<at::Tensor> &step_logits,
                        const at::Tensor &temps, const at::Tensor &offset, int64_t key, int64_t vocab_start,
                        int64_t step, at::Tensor &part, at::Tensor &out, int64_t out_stride, at::Tensor &tok,
                        at::Tensor &calls, const at::Tensor &peers, int64_t rank, bool bump_offset,
                        double deadline_s) {
    const int64_t nseq  = logits.size(0);
    const int64_t width = head.size(0);
    TORCH_CHECK(logits.dim() == 2 && nseq >= 1 && nseq <= MAX_SEQ, "logits [1 .. ", MAX_SEQ, " sequences, padded]");
    TORCH_CHECK(head.dim() == 2 && head.size(1) == DIM && head.is_contiguous() && embed.dim() == 2 &&
                    embed.size(1) == DIM && embed.is_contiguous() && width <= logits.size(1),
                "head [width, 256], embed [vocab, 256] contiguous");
    check(logits, logits, at::kBFloat16, "logits");
    check(embed, logits, at::kBFloat16, "embed");
    check(head, logits, at::kBFloat16, "head");
    TORCH_CHECK(anchor.device() == logits.device() && anchor.scalar_type() == at::kLong && anchor.dim() == 1 &&
                    anchor.size(0) >= nseq,
                "anchor [nseq] int64 (any stride)");
    check(temps, logits, at::kFloat, "temps");
    check(offset, logits, at::kLong, "offset");
    check(part, logits, at::kFloat, "part");
    check(out, logits, at::kLong, "out");
    check(tok, logits, at::kLong, "tok");
    check(calls, logits, at::kInt, "calls");
    TORCH_CHECK(peers.device().is_cpu() && peers.scalar_type() == at::kLong && peers.numel() >= 1 &&
                    peers.numel() <= MAX_TP,
                "peers: every rank's exchange buffer (int64, host)");
    Params p{};
    p.logits        = static_cast<const bfloat16 *>(logits.data_ptr());
    p.logits_stride = logits.stride(0);
    p.embed         = static_cast<const bfloat16 *>(embed.data_ptr());
    p.head          = static_cast<const bfloat16 *>(head.data_ptr());
    p.anchor        = anchor.data_ptr<int64_t>();
    p.anchor_stride = anchor.stride(0);
    if (step_logits) {
        check(*step_logits, logits, at::kFloat, "step_logits");
        TORCH_CHECK(step_logits->dim() == 2 && step_logits->size(0) >= nseq && step_logits->size(1) >= logits.size(1),
                    "step_logits [nseq, >= padded]");
        p.step_logits = step_logits->data_ptr<float>();
        p.sl_stride   = step_logits->stride(0);
    }
    p.temps       = temps.data_ptr<float>();
    p.offset      = offset.data_ptr<int64_t>();
    p.key_lo      = static_cast<uint32_t>(static_cast<uint64_t>(key) & 0xFFFFFFFFull);
    p.key_hi      = static_cast<uint32_t>(static_cast<uint64_t>(key) >> 32);
    p.vocab_start = static_cast<int>(vocab_start);
    p.width       = static_cast<int>(width);
    p.padded      = static_cast<int>(logits.size(1));
    p.step        = static_cast<int>(step);
    p.nseq        = static_cast<int>(nseq);
    p.blocks      = static_cast<int>((logits.size(1) + BLOCK_ROWS - 1) / BLOCK_ROWS);
    TORCH_CHECK(part.numel() >= 2 * nseq * p.blocks, "part [nseq, blocks, 2]");
    p.rank           = static_cast<int>(rank);
    p.tp             = static_cast<int>(peers.numel());
    p.bump_offset    = bump_offset ? 1 : 0;
    p.part           = part.data_ptr<float>();
    p.out            = out.data_ptr<int64_t>();
    p.out_stride     = out_stride;
    p.tok            = tok.data_ptr<int64_t>();
    p.calls          = calls.data_ptr<int>();
    p.deadline_ticks = static_cast<uint64_t>(deadline_s * 1e8); // the 100 MHz realtime clock
    for (int r = 0; r < p.tp; ++r) {
        p.recv[r] = reinterpret_cast<void *>(peers.data_ptr<int64_t>()[r]);
    }
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(logits.device());
    const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(logits.device().index()).stream();
    markov_sample_step_kernel<<<p.blocks, THREADS, 0, stream>>>(p);
    C10_HIP_KERNEL_LAUNCH_CHECK();
    markov_sample_finish_kernel<<<p.nseq, FINISH, 0, stream>>>(p);
    C10_HIP_KERNEL_LAUNCH_CHECK();
}

int cus_of(const at::Device &d) {
    int n = 0;
    C10_HIP_CHECK(hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, d.index()));
    return n;
}

// rows a CTA of the one-launch block over a padded width: 128 or 256 so the CTAs fit one a CU, else 0 (none fits;
// markov.block_rows mirrors it)
int markov_block_rows(int64_t padded, int device) {
    const int cus = cus_of(at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
    for (int rows : {ROWS_PER_PASS * 8, ROWS_PER_PASS * 16}) {
        if ((padded + rows - 1) / rows <= cus) {
            return rows;
        }
    }
    return 0;
}

// logits [nseq, gamma, padded] bf16 (any outer strides), step_logits [nseq, gamma, >= padded] f32 or none, out int64
// (sequence s's step j token at s * out_stride + j), packets int32 [2, MAX_SEQ, >= ctas, 4] zeroed once; the rest as
// markov_sample_step. The block's every step, the counter bumped once at the end when bump_offset.
void markov_sample_block(const at::Tensor &logits, const at::Tensor &embed, const at::Tensor &head,
                         const at::Tensor &anchor, const std::optional<at::Tensor> &step_logits,
                         const at::Tensor &temps, const at::Tensor &offset, int64_t key, int64_t vocab_start,
                         at::Tensor &packets, at::Tensor &out, int64_t out_stride, at::Tensor &tok,
                         at::Tensor &calls, const at::Tensor &peers, int64_t rank, bool bump_offset,
                         double deadline_s) {
    TORCH_CHECK(logits.dim() == 3 && logits.size(0) >= 1 && logits.size(0) <= MAX_SEQ && logits.stride(2) == 1,
                "logits [1 .. ", MAX_SEQ, " sequences, gamma, padded]");
    const int64_t nseq = logits.size(0), gamma = logits.size(1), padded = logits.size(2);
    const int64_t width = head.size(0);
    TORCH_CHECK(head.dim() == 2 && head.size(1) == DIM && head.is_contiguous() && embed.dim() == 2 &&
                    embed.size(1) == DIM && embed.is_contiguous() && width <= padded,
                "head [width, 256], embed [vocab, 256] contiguous");
    check(embed, logits, at::kBFloat16, "embed");
    check(head, logits, at::kBFloat16, "head");
    TORCH_CHECK(logits.scalar_type() == at::kBFloat16, "logits bf16");
    TORCH_CHECK(anchor.device() == logits.device() && anchor.scalar_type() == at::kLong && anchor.dim() == 1 &&
                    anchor.size(0) >= nseq,
                "anchor [nseq] int64 (any stride)");
    check(temps, logits, at::kFloat, "temps");
    check(offset, logits, at::kLong, "offset");
    check(out, logits, at::kLong, "out");
    check(tok, logits, at::kLong, "tok");
    check(calls, logits, at::kInt, "calls");
    check(packets, logits, at::kInt, "packets");
    TORCH_CHECK(peers.device().is_cpu() && peers.scalar_type() == at::kLong && peers.numel() >= 1 &&
                    peers.numel() <= MAX_TP,
                "peers: every rank's exchange buffer (int64, host)");
    const int rows = markov_block_rows(padded, logits.device().index());
    TORCH_CHECK(rows > 0, "the block's CTAs do not fit one a CU at width ", padded);
    TORCH_CHECK(gamma >= 1 && gamma <= MAX_GAMMA, "gamma 1 .. ", MAX_GAMMA);
    BlockParams p{};
    p.logits  = static_cast<const bfloat16 *>(logits.data_ptr());
    p.lg_seq  = logits.stride(0);
    p.lg_step = logits.stride(1);
    p.embed   = static_cast<const bfloat16 *>(embed.data_ptr());
    p.head    = static_cast<const bfloat16 *>(head.data_ptr());
    p.anchor  = anchor.data_ptr<int64_t>();
    p.anchor_stride = anchor.stride(0);
    if (step_logits) {
        check(*step_logits, logits, at::kFloat, "step_logits");
        TORCH_CHECK(step_logits->dim() == 3 && step_logits->size(0) >= nseq && step_logits->size(1) >= gamma &&
                        step_logits->size(2) >= padded,
                    "step_logits [nseq, gamma, >= padded]");
        p.step_logits = step_logits->data_ptr<float>();
        p.sl_seq      = step_logits->stride(0);
        p.sl_step     = step_logits->stride(1);
    }
    p.temps       = temps.data_ptr<float>();
    p.offset      = offset.data_ptr<int64_t>();
    p.key_lo      = static_cast<uint32_t>(static_cast<uint64_t>(key) & 0xFFFFFFFFull);
    p.key_hi      = static_cast<uint32_t>(static_cast<uint64_t>(key) >> 32);
    p.vocab_start = static_cast<int>(vocab_start);
    p.width       = static_cast<int>(width);
    p.padded      = static_cast<int>(padded);
    p.gamma       = static_cast<int>(gamma);
    p.nseq        = static_cast<int>(nseq);
    p.ctas        = static_cast<int>((padded + rows - 1) / rows);
    TORCH_CHECK(packets.numel() >= 2 * MAX_SEQ * p.ctas * 4, "packets [2, ", MAX_SEQ, ", >= ", p.ctas, ", 4]");
    p.rank           = static_cast<int>(rank);
    p.tp             = static_cast<int>(peers.numel());
    p.bump_offset    = bump_offset ? 1 : 0;
    p.packets        = static_cast<uint32x4 *>(packets.data_ptr());
    p.out            = out.data_ptr<int64_t>();
    p.out_stride     = out_stride;
    p.tok            = tok.data_ptr<int64_t>();
    p.calls          = calls.data_ptr<int>();
    p.deadline_ticks = static_cast<uint64_t>(deadline_s * 1e8);
    for (int r = 0; r < p.tp; ++r) {
        p.recv[r] = reinterpret_cast<void *>(peers.data_ptr<int64_t>()[r]);
    }
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(logits.device());
    const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(logits.device().index()).stream();
    if (rows == ROWS_PER_PASS * 8) {
        markov_sample_block_kernel<8><<<p.ctas, BLK_THREADS, 0, stream>>>(p);
    } else {
        markov_sample_block_kernel<16><<<p.ctas, BLK_THREADS, 0, stream>>>(p);
    }
    C10_HIP_KERNEL_LAUNCH_CHECK();
}

} // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("markov_sample_step(Tensor logits, Tensor embed, Tensor head, Tensor anchor, Tensor? step_logits, "
          "Tensor temps, Tensor offset, int key, int vocab_start, int step, Tensor(a!) part, Tensor(b!) out, "
          "int out_stride, Tensor(c!) tok, Tensor(d!) calls, Tensor peers, int rank, bool bump_offset, "
          "float deadline_s) -> ()");
    m.impl("markov_sample_step", at::kCUDA, &markov_sample_step);
    m.def("markov_sample_block(Tensor logits, Tensor embed, Tensor head, Tensor anchor, Tensor? step_logits, "
          "Tensor temps, Tensor(e!) offset, int key, int vocab_start, Tensor(a!) packets, Tensor(b!) out, "
          "int out_stride, Tensor(c!) tok, Tensor(d!) calls, Tensor peers, int rank, bool bump_offset, "
          "float deadline_s) -> ()");
    m.impl("markov_sample_block", at::kCUDA, &markov_sample_block);
}
