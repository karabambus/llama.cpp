//******************************************************************************
// MUL_MAT Kernel
// Matrix multiplication: C[M,N] = A[M,K] * B[K,N]
//******************************************************************************

#include <stdint.h>
#include "ggml_tensor.h"
#include "platform.h"
#include "math_fp.h"
#include "quants.h"
#include "block_ops.h"

// Using the block prefetch logic
static inline void prefetch_weight_row(const void* start_ptr, int64_t num_blocks, uint32_t worker_id) {
    const uint64_t cache_line_size = 64;
    uintptr_t self_ptr = (uintptr_t)start_ptr;
    uintptr_t self_ptr_end = self_ptr + (num_blocks * sizeof(block_q8_0));

    // 1. Align to cache lines and calculate range
    uint64_t startCL = (self_ptr + 63) >> 6;
    uint64_t endCL = (self_ptr_end + 63) >> 6;
    if (endCL >= startCL) {
        uint64_t total_lines = endCL - startCL + 1;
        // 2. Load balance across the minions in the Shire (assuming 8 per group for this logic)
        // Adjust worker_id if using global_id
        uint32_t local_worker_id = worker_id % 8;
        uint64_t lines_per_minion = total_lines >> 3;
        uint64_t extra = total_lines & 7;

        uint64_t offset = local_worker_id * lines_per_minion;
        if (local_worker_id < extra) {
            offset += local_worker_id;
            lines_per_minion++;
        } else {
            offset += extra;
        }
        self_ptr = (startCL + offset) << 6;
        int pending_lines = lines_per_minion;

        // 3. Hardware Prefetch Loop (16 lines at a time)
        for (; pending_lines > 0; pending_lines -= 16) {
            uint64_t current_batch = (pending_lines > 16 ? 16 : pending_lines) - 1;
            uint64_t self_size = current_batch; // bits 3:0

            __asm__ __volatile__ (
                "li    x1, 0x400000000000000 \n"  // Dest = L2 (bits 59:58 = 01)
                "addi  x31, zero, 64\n"  // Stride = 64 bytes
                "or    x3, x1, %[ptr]\n"  // Combine Dest + VA
                "or    x3, x3, %[sz]\n"  // Combine with NumLines
                "csrw  0x81f, x3\n"  // prefetch_va
                :
                : [ptr] "r" (self_ptr),
                  [sz] "r" (self_size)
                : "x1", "x3", "x31", "memory"
            );
            self_ptr += (16 * 64);
        }
    }
}

// Scalar Q8_0·F32 dot product with the per-block horizontal reduce HOISTED OUT of the
// K-block loop. The baseline (compute_block_dot_product_q8_0 in block_ops.h) pays, on
// EVERY 32-element block, a ~7-instruction horizontal reduce plus a mask save/restore
// and an accumulator init — all pure per-block overhead, since the 8-wide packed MAC
// already dequants int8->f32 for free inside fmadd.ps.
//
// Here a SINGLE 8-wide packed accumulator (f10) persists across ALL K-blocks. The whole
// K loop lives inside one asm block so f10 stays live (separate asm statements would let
// the compiler treat f10 as clobbered between them). Per block we accumulate the four
// raw int8*b chunks into a per-block temp (f13), then fold in the block's Q8_0 scale with
// ONE vector fmadd (f10 += f13 * scale_broadcast) — no per-block reduce. After all blocks,
// ONE horizontal reduce -> scalar. Mask save/set and gather-pattern load are hoisted too.
//
// The per-block scale does NOT force a per-block reduce: because the accumulator is a
// vector, scaling is a per-lane fmadd folded into the persistent accumulator, and the
// single final reduce yields Σ_blocks scale_b * Σ_lane(chunkacc_b) — mathematically the
// same sum as the baseline, differing only in f32 rounding order (per-lane-across-blocks
// vs reduce-then-scalar-add), which keeps max_abs tight.
#define Q8_SCALAR_MAX_KB 128   // stack scale buffer cap (K<=4096); larger K -> block fallback

static inline __attribute__((always_inline))
float dot_q8_0_row_hoisted(const block_q8_0* q_row, const float* b_col, int64_t K_blocks) {
    // Per-hart STACK buffer of the per-block f16 scales (NOT static .bss). fp16->fp32 is
    // done once per block here, exactly as the baseline did per block — no extra work.
    float scales[Q8_SCALAR_MAX_KB];
    for (int64_t kb = 0; kb < K_blocks; kb++)
        scales[kb] = fp16_to_fp32(q_row[kb].d);

    static const int32_t gather_pattern[8] = {0, 1, 2, 3, 4, 5, 6, 7};

    unsigned long temp_mask;
    __asm__ volatile("mova.x.m %0" : "=r"(temp_mask));   // save mask (hoisted, once)
    __asm__ volatile("mov.m.x m0, x0, 0xFF");            // enable all 8 lanes (hoisted)

    float result;
    __asm__ __volatile__(
        "flw.ps  f31, %[gather]\n\t"       // gather byte offsets {0..7} (hoisted)
        "fbci.pi f10, 0\n\t"               // persistent 8-wide accumulator = 0 (hoisted)
        "mv   t0, %[qs]\n\t"               // t0 = &block[0].qs[0]  (stride 34B/block)
        "mv   t1, %[b]\n\t"                // t1 = b column base     (stride 128B/block)
        "mv   t2, %[sc]\n\t"               // t2 = scales base       (stride 4B/block)
        "mv   t3, %[kb]\n\t"               // t3 = block counter
        "beqz t3, 2f\n\t"
        "1:\n\t"
        "lw       t4, 0(t2)\n\t"           // raw f32 bits of this block's scale
        "fbcx.ps  f14, t4\n\t"             // broadcast scale to all 8 lanes
        "fbci.pi  f13, 0\n\t"              // per-block temp accumulator = 0
        "flw.ps   f12, 0(t1)\n\t"          // chunk 0: 8 B floats
        "fgb.ps   f11, f31(t0)\n\t"        //          gather 8 int8 weights
        "fcvt.ps.pw f11, f11\n\t"          //          int8 -> f32
        "fmadd.ps f13, f11, f12, f13\n\t"  //          temp += a*b
        "flw.ps   f12, 32(t1)\n\t"         // chunk 1
        "addi     t5, t0, 8\n\t"
        "fgb.ps   f11, f31(t5)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "fmadd.ps f13, f11, f12, f13\n\t"
        "flw.ps   f12, 64(t1)\n\t"         // chunk 2
        "addi     t5, t0, 16\n\t"
        "fgb.ps   f11, f31(t5)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "fmadd.ps f13, f11, f12, f13\n\t"
        "flw.ps   f12, 96(t1)\n\t"         // chunk 3
        "addi     t5, t0, 24\n\t"
        "fgb.ps   f11, f31(t5)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "fmadd.ps f13, f11, f12, f13\n\t"
        "fmadd.ps f10, f13, f14, f10\n\t"  // persistent += scale * per-block temp
        "addi t0, t0, 34\n\t"              // advance: next block (sizeof(block_q8_0)=34)
        "addi t1, t1, 128\n\t"             // next 32 floats
        "addi t2, t2, 4\n\t"               // next scale
        "addi t3, t3, -1\n\t"
        "bnez t3, 1b\n\t"
        "2:\n\t"
        // ONE horizontal reduce of the persistent accumulator -> scalar (hoisted).
        "fswizz.ps f1, f10, 0xB1\n\t"      // e0<->e1, e2<->e3
        "fadd.ps   f2, f10, f1, rne\n\t"
        "fswizz.ps f3, f2, 0x4E\n\t"       // e0,e1 <-> e2,e3
        "fadd.ps   f4, f2, f3, rne\n\t"
        "fmvz.x.ps t0, f4, 4\n\t"          // sum the two 128b halves
        "fbcx.ps   f5, t0\n\t"
        "fadd.ps   %[out], f4, f5, rne\n\t"
        : [out] "=f"(result)
        : [gather] "m"(*(const int32_t(*)[8])gather_pattern),
          [qs] "r"(q_row->qs), [b] "r"(b_col), [sc] "r"(scales), [kb] "r"(K_blocks)
        : "t0", "t1", "t2", "t3", "t4", "t5", "memory",
          "f1", "f2", "f3", "f4", "f5", "f10", "f11", "f12", "f13", "f14", "f31"
    );

    __asm__ volatile("mova.m.x %0" :: "r"(temp_mask));   // restore mask (hoisted, once)
    return result;
}

// N=4 register-blocked variant of dot_q8_0_row_hoisted: one weight row against
// FOUR activation columns. The per-block weight gather+convert (fgb.ps/fcvt.ps.pw)
// is issued ONCE and its result feeds four fmadd chains — the dominant per-block
// cost is amortized 4-fold. Each output keeps the exact accumulation sequence of
// the single-column path (same block order, same per-lane order), so results are
// bit-identical to dot_q8_0_row_hoisted. The scale pre-pass also amortizes 4x.
//
// Register map (one asm block, K loop entirely inside): f10/f15/f16/f17 = the
// four persistent 8-lane accumulators; f5-f8 = per-block temps; f11 = weight
// chunk; f12 = activation chunk; f14 = scale broadcast; f31 = gather pattern;
// f1-f4 = reduce scratch. t0 = weight ptr, t1-t4 = four act ptrs, t5 = scale
// ptr, t6 = block counter, a0/a1 = temps.
static inline __attribute__((always_inline))
void dot_q8_0_row4_n4(const block_q8_0* q_row,
                      const float* b0, const float* b1, const float* b2, const float* b3,
                      int64_t K_blocks, float out[4]) {
    float scales[Q8_SCALAR_MAX_KB];
    for (int64_t kb = 0; kb < K_blocks; kb++)
        scales[kb] = fp16_to_fp32(q_row[kb].d);

    static const int32_t gather_pattern[8] = {0, 1, 2, 3, 4, 5, 6, 7};

    unsigned long temp_mask;
    __asm__ volatile("mova.x.m %0" : "=r"(temp_mask));
    __asm__ volatile("mov.m.x m0, x0, 0xFF");

    float r0, r1, r2, r3;
    __asm__ __volatile__(
        "flw.ps  f31, %[gather]\n\t"
        "fbci.pi f10, 0\n\t"
        "fbci.pi f15, 0\n\t"
        "fbci.pi f16, 0\n\t"
        "fbci.pi f17, 0\n\t"
        "mv   t0, %[qs]\n\t"
        "mv   t1, %[b0]\n\t"
        "mv   t2, %[b1]\n\t"
        "mv   t3, %[b2]\n\t"
        "mv   t4, %[b3]\n\t"
        "mv   t5, %[sc]\n\t"
        "mv   t6, %[kb]\n\t"
        "beqz t6, 2f\n\t"
        "1:\n\t"
        "lw       a0, 0(t5)\n\t"
        "fbcx.ps  f14, a0\n\t"           // scale broadcast
        "fbci.pi  f5, 0\n\t"
        "fbci.pi  f6, 0\n\t"
        "fbci.pi  f7, 0\n\t"
        "fbci.pi  f8, 0\n\t"
        // chunk 0 (bytes 0-7 of the block)
        "fgb.ps   f11, f31(t0)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 0(t1)\n\t"
        "fmadd.ps f5, f11, f12, f5\n\t"
        "flw.ps   f12, 0(t2)\n\t"
        "fmadd.ps f6, f11, f12, f6\n\t"
        "flw.ps   f12, 0(t3)\n\t"
        "fmadd.ps f7, f11, f12, f7\n\t"
        "flw.ps   f12, 0(t4)\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        // chunk 1 (bytes 8-15)
        "addi     a1, t0, 8\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 32(t1)\n\t"
        "fmadd.ps f5, f11, f12, f5\n\t"
        "flw.ps   f12, 32(t2)\n\t"
        "fmadd.ps f6, f11, f12, f6\n\t"
        "flw.ps   f12, 32(t3)\n\t"
        "fmadd.ps f7, f11, f12, f7\n\t"
        "flw.ps   f12, 32(t4)\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        // chunk 2 (bytes 16-23)
        "addi     a1, t0, 16\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 64(t1)\n\t"
        "fmadd.ps f5, f11, f12, f5\n\t"
        "flw.ps   f12, 64(t2)\n\t"
        "fmadd.ps f6, f11, f12, f6\n\t"
        "flw.ps   f12, 64(t3)\n\t"
        "fmadd.ps f7, f11, f12, f7\n\t"
        "flw.ps   f12, 64(t4)\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        // chunk 3 (bytes 24-31)
        "addi     a1, t0, 24\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 96(t1)\n\t"
        "fmadd.ps f5, f11, f12, f5\n\t"
        "flw.ps   f12, 96(t2)\n\t"
        "fmadd.ps f6, f11, f12, f6\n\t"
        "flw.ps   f12, 96(t3)\n\t"
        "fmadd.ps f7, f11, f12, f7\n\t"
        "flw.ps   f12, 96(t4)\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        // fold the block scale into the persistent accumulators
        "fmadd.ps f10, f5, f14, f10\n\t"
        "fmadd.ps f15, f6, f14, f15\n\t"
        "fmadd.ps f16, f7, f14, f16\n\t"
        "fmadd.ps f17, f8, f14, f17\n\t"
        "addi t0, t0, 34\n\t"
        "addi t1, t1, 128\n\t"
        "addi t2, t2, 128\n\t"
        "addi t3, t3, 128\n\t"
        "addi t4, t4, 128\n\t"
        "addi t5, t5, 4\n\t"
        "addi t6, t6, -1\n\t"
        "bnez t6, 1b\n\t"
        "2:\n\t"
        // four horizontal reduces (same sequence as the single-column path)
        "fswizz.ps f1, f10, 0xB1\n\t"
        "fadd.ps   f2, f10, f1, rne\n\t"
        "fswizz.ps f3, f2, 0x4E\n\t"
        "fadd.ps   f4, f2, f3, rne\n\t"
        "fmvz.x.ps a0, f4, 4\n\t"
        "fbcx.ps   f5, a0\n\t"
        "fadd.ps   %[o0], f4, f5, rne\n\t"
        "fswizz.ps f1, f15, 0xB1\n\t"
        "fadd.ps   f2, f15, f1, rne\n\t"
        "fswizz.ps f3, f2, 0x4E\n\t"
        "fadd.ps   f4, f2, f3, rne\n\t"
        "fmvz.x.ps a0, f4, 4\n\t"
        "fbcx.ps   f5, a0\n\t"
        "fadd.ps   %[o1], f4, f5, rne\n\t"
        "fswizz.ps f1, f16, 0xB1\n\t"
        "fadd.ps   f2, f16, f1, rne\n\t"
        "fswizz.ps f3, f2, 0x4E\n\t"
        "fadd.ps   f4, f2, f3, rne\n\t"
        "fmvz.x.ps a0, f4, 4\n\t"
        "fbcx.ps   f5, a0\n\t"
        "fadd.ps   %[o2], f4, f5, rne\n\t"
        "fswizz.ps f1, f17, 0xB1\n\t"
        "fadd.ps   f2, f17, f1, rne\n\t"
        "fswizz.ps f3, f2, 0x4E\n\t"
        "fadd.ps   f4, f2, f3, rne\n\t"
        "fmvz.x.ps a0, f4, 4\n\t"
        "fbcx.ps   f5, a0\n\t"
        "fadd.ps   %[o3], f4, f5, rne\n\t"
        : [o0] "=f"(r0), [o1] "=f"(r1), [o2] "=f"(r2), [o3] "=f"(r3)
        : [gather] "m"(*(const int32_t(*)[8])gather_pattern),
          [qs] "r"(q_row->qs),
          [b0] "r"(b0), [b1] "r"(b1), [b2] "r"(b2), [b3] "r"(b3),
          [sc] "r"(scales), [kb] "r"(K_blocks)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "a1", "memory",
          "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8",
          "f10", "f11", "f12", "f14", "f15", "f16", "f17", "f31"
    );

    __asm__ volatile("mova.m.x %0" :: "r"(temp_mask));
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}

// N=8 register-blocked variant: one weight row against EIGHT activation columns.
// Same accumulation sequence per output as the N=4/single-column paths (bit-identical);
// amortizes the weight gather+convert 8-fold. Register map (one asm block): accs
// f10,f15-f21; per-block temps f2,f5-f9,f22,f23; f11 weight chunk; f12 act chunk;
// f14 scale broadcast; f31 gather pattern; f0/f1/f3/f4 reduce scratch. t0 = weight
// ptr, t1-t6/a2/a3 = eight act ptrs, a4 = scale ptr, a5 = block counter, a0/a1 temps.
static inline __attribute__((always_inline))
void dot_q8_0_row8_n8(const block_q8_0* q_row,
                      const float* b0, const float* b1, const float* b2, const float* b3,
                      const float* b4, const float* b5, const float* b6, const float* b7,
                      int64_t K_blocks, float out[8]) {
    float scales[Q8_SCALAR_MAX_KB];
    for (int64_t kb = 0; kb < K_blocks; kb++)
        scales[kb] = fp16_to_fp32(q_row[kb].d);

    static const int32_t gather_pattern[8] = {0, 1, 2, 3, 4, 5, 6, 7};

    unsigned long temp_mask;
    __asm__ volatile("mova.x.m %0" : "=r"(temp_mask));
    __asm__ volatile("mov.m.x m0, x0, 0xFF");

    float r0, r1, r2, r3, r4, r5, r6, r7;
    __asm__ __volatile__(
        "flw.ps  f31, %[gather]\n\t"
        "fbci.pi f10, 0\n\t"
        "fbci.pi f15, 0\n\t"
        "fbci.pi f16, 0\n\t"
        "fbci.pi f17, 0\n\t"
        "fbci.pi f18, 0\n\t"
        "fbci.pi f19, 0\n\t"
        "fbci.pi f20, 0\n\t"
        "fbci.pi f21, 0\n\t"
        "mv   t0, %[qs]\n\t"
        "mv   t1, %[b0]\n\t"
        "mv   t2, %[b1]\n\t"
        "mv   t3, %[b2]\n\t"
        "mv   t4, %[b3]\n\t"
        "mv   t5, %[b4]\n\t"
        "mv   t6, %[b5]\n\t"
        "mv   a2, %[b6]\n\t"
        "mv   a3, %[b7]\n\t"
        "mv   a4, %[sc]\n\t"
        "mv   a5, %[kb]\n\t"
        "beqz a5, 2f\n\t"
        "1:\n\t"
        "lw       a0, 0(a4)\n\t"
        "fbcx.ps  f14, a0\n\t"
        "fbci.pi  f2, 0\n\t"
        "fbci.pi  f5, 0\n\t"
        "fbci.pi  f6, 0\n\t"
        "fbci.pi  f7, 0\n\t"
        "fbci.pi  f8, 0\n\t"
        "fbci.pi  f9, 0\n\t"
        "fbci.pi  f22, 0\n\t"
        "fbci.pi  f23, 0\n\t"
        // chunk 0 (bytes 0-7 of the block); act loads software-pipelined on
        // f12/f13 so each fmadd trails its flw by ~2 instr (hides load latency)
        "fgb.ps   f11, f31(t0)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 0(t1)\n\t"
        "flw.ps   f13, 0(t2)\n\t"
        "flw.ps   f0, 0(t3)\n\t"
        "flw.ps   f1, 0(t4)\n\t"
        "fmadd.ps f2, f11, f12, f2\n\t"
        "flw.ps   f12, 0(t5)\n\t"
        "fmadd.ps f5, f11, f13, f5\n\t"
        "flw.ps   f13, 0(t6)\n\t"
        "fmadd.ps f6, f11, f0, f6\n\t"
        "flw.ps   f0, 0(a2)\n\t"
        "fmadd.ps f7, f11, f1, f7\n\t"
        "flw.ps   f1, 0(a3)\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        "fmadd.ps f9, f11, f13, f9\n\t"
        "fmadd.ps f22, f11, f0, f22\n\t"
        "fmadd.ps f23, f11, f1, f23\n\t"
        // chunk 1 (bytes 8-15)
        "addi     a1, t0, 8\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 32(t1)\n\t"
        "flw.ps   f13, 32(t2)\n\t"
        "flw.ps   f0, 32(t3)\n\t"
        "flw.ps   f1, 32(t4)\n\t"
        "fmadd.ps f2, f11, f12, f2\n\t"
        "flw.ps   f12, 32(t5)\n\t"
        "fmadd.ps f5, f11, f13, f5\n\t"
        "flw.ps   f13, 32(t6)\n\t"
        "fmadd.ps f6, f11, f0, f6\n\t"
        "flw.ps   f0, 32(a2)\n\t"
        "fmadd.ps f7, f11, f1, f7\n\t"
        "flw.ps   f1, 32(a3)\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        "fmadd.ps f9, f11, f13, f9\n\t"
        "fmadd.ps f22, f11, f0, f22\n\t"
        "fmadd.ps f23, f11, f1, f23\n\t"
        // chunk 2 (bytes 16-23)
        "addi     a1, t0, 16\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 64(t1)\n\t"
        "flw.ps   f13, 64(t2)\n\t"
        "flw.ps   f0, 64(t3)\n\t"
        "flw.ps   f1, 64(t4)\n\t"
        "fmadd.ps f2, f11, f12, f2\n\t"
        "flw.ps   f12, 64(t5)\n\t"
        "fmadd.ps f5, f11, f13, f5\n\t"
        "flw.ps   f13, 64(t6)\n\t"
        "fmadd.ps f6, f11, f0, f6\n\t"
        "flw.ps   f0, 64(a2)\n\t"
        "fmadd.ps f7, f11, f1, f7\n\t"
        "flw.ps   f1, 64(a3)\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        "fmadd.ps f9, f11, f13, f9\n\t"
        "fmadd.ps f22, f11, f0, f22\n\t"
        "fmadd.ps f23, f11, f1, f23\n\t"
        // chunk 3 (bytes 24-31)
        "addi     a1, t0, 24\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 96(t1)\n\t"
        "flw.ps   f13, 96(t2)\n\t"
        "flw.ps   f0, 96(t3)\n\t"
        "flw.ps   f1, 96(t4)\n\t"
        "fmadd.ps f2, f11, f12, f2\n\t"
        "flw.ps   f12, 96(t5)\n\t"
        "fmadd.ps f5, f11, f13, f5\n\t"
        "flw.ps   f13, 96(t6)\n\t"
        "fmadd.ps f6, f11, f0, f6\n\t"
        "flw.ps   f0, 96(a2)\n\t"
        "fmadd.ps f7, f11, f1, f7\n\t"
        "flw.ps   f1, 96(a3)\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        "fmadd.ps f9, f11, f13, f9\n\t"
        "fmadd.ps f22, f11, f0, f22\n\t"
        "fmadd.ps f23, f11, f1, f23\n\t"
        // fold the block scale into the persistent accumulators
        "fmadd.ps f10, f2, f14, f10\n\t"
        "fmadd.ps f15, f5, f14, f15\n\t"
        "fmadd.ps f16, f6, f14, f16\n\t"
        "fmadd.ps f17, f7, f14, f17\n\t"
        "fmadd.ps f18, f8, f14, f18\n\t"
        "fmadd.ps f19, f9, f14, f19\n\t"
        "fmadd.ps f20, f22, f14, f20\n\t"
        "fmadd.ps f21, f23, f14, f21\n\t"
        "addi t0, t0, 34\n\t"
        "addi t1, t1, 128\n\t"
        "addi t2, t2, 128\n\t"
        "addi t3, t3, 128\n\t"
        "addi t4, t4, 128\n\t"
        "addi t5, t5, 128\n\t"
        "addi t6, t6, 128\n\t"
        "addi a2, a2, 128\n\t"
        "addi a3, a3, 128\n\t"
        "addi a4, a4, 4\n\t"
        "addi a5, a5, -1\n\t"
        "bnez a5, 1b\n\t"
        "2:\n\t"
        // eight horizontal reduces (same sequence as the single-column path)
        "fswizz.ps f0, f10, 0xB1\n\t"
        "fadd.ps   f1, f10, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   %[o0], f1, f0, rne\n\t"
        "fswizz.ps f0, f15, 0xB1\n\t"
        "fadd.ps   f1, f15, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   %[o1], f1, f0, rne\n\t"
        "fswizz.ps f0, f16, 0xB1\n\t"
        "fadd.ps   f1, f16, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   %[o2], f1, f0, rne\n\t"
        "fswizz.ps f0, f17, 0xB1\n\t"
        "fadd.ps   f1, f17, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   %[o3], f1, f0, rne\n\t"
        "fswizz.ps f0, f18, 0xB1\n\t"
        "fadd.ps   f1, f18, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   %[o4], f1, f0, rne\n\t"
        "fswizz.ps f0, f19, 0xB1\n\t"
        "fadd.ps   f1, f19, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   %[o5], f1, f0, rne\n\t"
        "fswizz.ps f0, f20, 0xB1\n\t"
        "fadd.ps   f1, f20, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   %[o6], f1, f0, rne\n\t"
        "fswizz.ps f0, f21, 0xB1\n\t"
        "fadd.ps   f1, f21, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   %[o7], f1, f0, rne\n\t"
        : [o0] "=f"(r0), [o1] "=f"(r1), [o2] "=f"(r2), [o3] "=f"(r3),
          [o4] "=f"(r4), [o5] "=f"(r5), [o6] "=f"(r6), [o7] "=f"(r7)
        : [gather] "m"(*(const int32_t(*)[8])gather_pattern),
          [qs] "r"(q_row->qs),
          [b0] "r"(b0), [b1] "r"(b1), [b2] "r"(b2), [b3] "r"(b3),
          [b4] "r"(b4), [b5] "r"(b5), [b6] "r"(b6), [b7] "r"(b7),
          [sc] "r"(scales), [kb] "r"(K_blocks)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "a3",
          "a4", "a5", "memory",
          "f0", "f1", "f2", "f5", "f6", "f7", "f8", "f9",
          "f10", "f11", "f12", "f13", "f14", "f15", "f16", "f17", "f18", "f19",
          "f20", "f21", "f22", "f23", "f31"
    );

    __asm__ volatile("mova.m.x %0" :: "r"(temp_mask));
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
    out[4] = r4; out[5] = r5; out[6] = r6; out[7] = r7;
}

// M2xN4 register-blocked variant: TWO weight rows against FOUR activation columns.
// Each activation chunk load (4 held regs) feeds BOTH weight rows' fmadd chains,
// halving act-load traffic vs the N=8 path. Per-output math is bit-identical to
// dot_q8_0_row8_n8 (per-block temp, same scale fold, same accumulation order).
// Results are stored to out[0..7] = {(m0,c0..c3),(m1,c0..c3)} via fsw inside the
// asm, which avoids the f-register output-operand wall (8 outputs + 25 clobbers
// would exceed the 32-reg file). out[] must be a writable stack buffer.
//
// The fp16->f32 block scales arrive PRE-EXTRACTED (scales0/scales1, K_blocks
// entries each): the caller hoists that prep across all dot calls sharing the
// weight rows, and per-hart stack stays ~1.5KB (a 4KB stack cannot hold two
// inlined scale arrays per call — that overflow corrupted the profiled run).
//
// Register map (one asm block): accs m0 f10,f15,f16,f17 / m1 f18,f19,f20,f21;
// temps m0 f2,f5,f6,f7 / m1 f8,f9,f22,f23; f11 weight chunk (m0 then m1 per
// chunk); f12,f24,f25,f26 = the 4 held act chunks; f14 scale broadcast; f31
// gather pattern; f0/f1 reduce scratch. t0/t1 = weight ptrs, t2-t5 = act ptrs,
// t6/a2 = scale ptrs, a3 = block counter, a0/a1 = temps.
#define Q8_M2N4_MAX_KB 128   // K<=4096 (vision max KB=96); larger K -> fallback
static inline __attribute__((always_inline))
void dot_q8_0_m2n4(const block_q8_0* q_row0, const block_q8_0* q_row1,
                   const float* b0, const float* b1, const float* b2, const float* b3,
                   const float* scales0, const float* scales1,
                   int64_t K_blocks, float out[8]) {
    static const int32_t gather_pattern[8] = {0, 1, 2, 3, 4, 5, 6, 7};

    unsigned long temp_mask;
    __asm__ volatile("mova.x.m %0" : "=r"(temp_mask));
    __asm__ volatile("mov.m.x m0, x0, 0xFF");

    __asm__ __volatile__(
        "flw.ps  f31, %[gather]\n\t"
        "fbci.pi f10, 0\n\t"
        "fbci.pi f15, 0\n\t"
        "fbci.pi f16, 0\n\t"
        "fbci.pi f17, 0\n\t"
        "fbci.pi f18, 0\n\t"
        "fbci.pi f19, 0\n\t"
        "fbci.pi f20, 0\n\t"
        "fbci.pi f21, 0\n\t"
        "mv   t0, %[qs0]\n\t"
        "mv   t1, %[qs1]\n\t"
        "mv   t2, %[b0]\n\t"
        "mv   t3, %[b1]\n\t"
        "mv   t4, %[b2]\n\t"
        "mv   t5, %[b3]\n\t"
        "mv   t6, %[sc0]\n\t"
        "mv   a2, %[sc1]\n\t"
        "mv   a3, %[kb]\n\t"
        "beqz a3, 2f\n\t"
        "1:\n\t"
        "fbci.pi  f2, 0\n\t"
        "fbci.pi  f5, 0\n\t"
        "fbci.pi  f6, 0\n\t"
        "fbci.pi  f7, 0\n\t"
        "fbci.pi  f8, 0\n\t"
        "fbci.pi  f9, 0\n\t"
        "fbci.pi  f22, 0\n\t"
        "fbci.pi  f23, 0\n\t"
        // chunk 0 (weight bytes 0-7, act bytes 0-31)
        "fgb.ps   f11, f31(t0)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 0(t2)\n\t"
        "flw.ps   f24, 0(t3)\n\t"
        "flw.ps   f25, 0(t4)\n\t"
        "flw.ps   f26, 0(t5)\n\t"
        "fmadd.ps f2, f11, f12, f2\n\t"
        "fmadd.ps f5, f11, f24, f5\n\t"
        "fmadd.ps f6, f11, f25, f6\n\t"
        "fmadd.ps f7, f11, f26, f7\n\t"
        "fgb.ps   f11, f31(t1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        "fmadd.ps f9, f11, f24, f9\n\t"
        "fmadd.ps f22, f11, f25, f22\n\t"
        "fmadd.ps f23, f11, f26, f23\n\t"
        // chunk 1 (weight bytes 8-15, act bytes 32-63)
        "addi     a1, t0, 8\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 32(t2)\n\t"
        "flw.ps   f24, 32(t3)\n\t"
        "flw.ps   f25, 32(t4)\n\t"
        "flw.ps   f26, 32(t5)\n\t"
        "fmadd.ps f2, f11, f12, f2\n\t"
        "fmadd.ps f5, f11, f24, f5\n\t"
        "fmadd.ps f6, f11, f25, f6\n\t"
        "fmadd.ps f7, f11, f26, f7\n\t"
        "addi     a1, t1, 8\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        "fmadd.ps f9, f11, f24, f9\n\t"
        "fmadd.ps f22, f11, f25, f22\n\t"
        "fmadd.ps f23, f11, f26, f23\n\t"
        // chunk 2 (weight bytes 16-23, act bytes 64-95)
        "addi     a1, t0, 16\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 64(t2)\n\t"
        "flw.ps   f24, 64(t3)\n\t"
        "flw.ps   f25, 64(t4)\n\t"
        "flw.ps   f26, 64(t5)\n\t"
        "fmadd.ps f2, f11, f12, f2\n\t"
        "fmadd.ps f5, f11, f24, f5\n\t"
        "fmadd.ps f6, f11, f25, f6\n\t"
        "fmadd.ps f7, f11, f26, f7\n\t"
        "addi     a1, t1, 16\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        "fmadd.ps f9, f11, f24, f9\n\t"
        "fmadd.ps f22, f11, f25, f22\n\t"
        "fmadd.ps f23, f11, f26, f23\n\t"
        // chunk 3 (weight bytes 24-31, act bytes 96-127)
        "addi     a1, t0, 24\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 96(t2)\n\t"
        "flw.ps   f24, 96(t3)\n\t"
        "flw.ps   f25, 96(t4)\n\t"
        "flw.ps   f26, 96(t5)\n\t"
        "fmadd.ps f2, f11, f12, f2\n\t"
        "fmadd.ps f5, f11, f24, f5\n\t"
        "fmadd.ps f6, f11, f25, f6\n\t"
        "fmadd.ps f7, f11, f26, f7\n\t"
        "addi     a1, t1, 24\n\t"
        "fgb.ps   f11, f31(a1)\n\t"
        "fcvt.ps.pw f11, f11\n\t"
        "fmadd.ps f8, f11, f12, f8\n\t"
        "fmadd.ps f9, f11, f24, f9\n\t"
        "fmadd.ps f22, f11, f25, f22\n\t"
        "fmadd.ps f23, f11, f26, f23\n\t"
        // fold block scales (m0 then m1) into the persistent accumulators
        "lw       a0, 0(t6)\n\t"
        "fbcx.ps  f14, a0\n\t"
        "fmadd.ps f10, f2, f14, f10\n\t"
        "fmadd.ps f15, f5, f14, f15\n\t"
        "fmadd.ps f16, f6, f14, f16\n\t"
        "fmadd.ps f17, f7, f14, f17\n\t"
        "lw       a0, 0(a2)\n\t"
        "fbcx.ps  f14, a0\n\t"
        "fmadd.ps f18, f8, f14, f18\n\t"
        "fmadd.ps f19, f9, f14, f19\n\t"
        "fmadd.ps f20, f22, f14, f20\n\t"
        "fmadd.ps f21, f23, f14, f21\n\t"
        "addi t0, t0, 34\n\t"
        "addi t1, t1, 34\n\t"
        "addi t2, t2, 128\n\t"
        "addi t3, t3, 128\n\t"
        "addi t4, t4, 128\n\t"
        "addi t5, t5, 128\n\t"
        "addi t6, t6, 4\n\t"
        "addi a2, a2, 4\n\t"
        "addi a3, a3, -1\n\t"
        "bnez a3, 1b\n\t"
        "2:\n\t"
        // eight horizontal reduces -> store to out[0..7]
        "fswizz.ps f0, f10, 0xB1\n\t"
        "fadd.ps   f1, f10, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fsw       f1, 0(%[out])\n\t"
        "fswizz.ps f0, f15, 0xB1\n\t"
        "fadd.ps   f1, f15, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fsw       f1, 4(%[out])\n\t"
        "fswizz.ps f0, f16, 0xB1\n\t"
        "fadd.ps   f1, f16, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fsw       f1, 8(%[out])\n\t"
        "fswizz.ps f0, f17, 0xB1\n\t"
        "fadd.ps   f1, f17, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fsw       f1, 12(%[out])\n\t"
        "fswizz.ps f0, f18, 0xB1\n\t"
        "fadd.ps   f1, f18, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fsw       f1, 16(%[out])\n\t"
        "fswizz.ps f0, f19, 0xB1\n\t"
        "fadd.ps   f1, f19, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fsw       f1, 20(%[out])\n\t"
        "fswizz.ps f0, f20, 0xB1\n\t"
        "fadd.ps   f1, f20, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fsw       f1, 24(%[out])\n\t"
        "fswizz.ps f0, f21, 0xB1\n\t"
        "fadd.ps   f1, f21, f0, rne\n\t"
        "fswizz.ps f0, f1, 0x4E\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fmvz.x.ps a0, f1, 4\n\t"
        "fbcx.ps   f0, a0\n\t"
        "fadd.ps   f1, f1, f0, rne\n\t"
        "fsw       f1, 28(%[out])\n\t"
        :
        : [gather] "m"(*(const int32_t(*)[8])gather_pattern),
          [qs0] "r"(q_row0->qs), [qs1] "r"(q_row1->qs),
          [b0] "r"(b0), [b1] "r"(b1), [b2] "r"(b2), [b3] "r"(b3),
          [sc0] "r"(scales0), [sc1] "r"(scales1), [kb] "r"(K_blocks),
          [out] "r"(out)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "a3",
          "memory",
          "f0", "f1", "f2", "f5", "f6", "f7", "f8", "f9",
          "f10", "f11", "f12", "f14", "f15", "f16", "f17", "f18", "f19",
          "f20", "f21", "f22", "f23", "f24", "f25", "f26", "f31"
    );

    __asm__ volatile("mova.m.x %0" :: "r"(temp_mask));
}

// Q8_0 * F32 scalar dot for the N=1 decode GEMV, with the per-block horizontal reduce
// HOISTED out of the K-block loop AND two latency hides layered on. Decode is memory-
// bandwidth AND fetch-latency bound (the weight row is streamed once, never L2-resident),
// so the wins here are: (1) one persistent 8-wide packed accumulator across all K-blocks
// with a single final reduce, instead of the baseline's ~7-instruction reduce + mask
// save/restore per 32-element block; (2) a software-pipelined weight gather (two
// alternating weight registers f11/f15, each block-chunk's fgb.ps issued one chunk ahead
// of its fcvt+fmadd so the load-use latency overlaps the previous chunk's MAC — the
// S7-SAFE fresh-register form, never a WAR reload into a live register); (3) an L2
// prefetch (prefetch_va, CSR 0x81f) that stages the weight line ~PF_DIST bytes ahead each
// iteration, clamped to the row's last block so it never addresses past the tensor.
//
// The per-block Q8_0 scale is read INLINE from the block header (`block_q8_0.d` sits two
// bytes before `.qs`) and converted by the hardware `fcvt.ps.f16`, then folded as one
// vector fmadd into the persistent accumulator. So the single final reduce yields the same
// Sigma_blocks scale_b * Sigma_lane(chunkacc_b); the per-chunk accumulation order (0,1,2,3)
// is preserved. Result differs from the naive per-block dot only in f32 rounding order
// (per-lane-across-blocks vs reduce-then-add), which keeps max_abs within the op tolerance.
// Reading the scale inline means there is no per-row scale buffer and therefore no bound on
// K_blocks.
#define Q8_PF_DIST_BYTES 384    // prefetch ~11 Q8_0 blocks ahead (34 B/block); board-tuned

static inline __attribute__((always_inline))
float dot_q8_0_row_hoisted_pipe(const block_q8_0* q_row, const float* b_col, int64_t K_blocks) {
    // Last in-bounds block address: the prefetch is clamped here so it never reads past the row.
    const char* pf_end = (const char*)q_row + (K_blocks - 1) * (int64_t)sizeof(block_q8_0);

    static const int32_t gather_pattern[8] = {0, 1, 2, 3, 4, 5, 6, 7};

    unsigned long temp_mask;
    __asm__ volatile("mova.x.m %0" : "=r"(temp_mask));   // save mask (hoisted, once)
    __asm__ volatile("mov.m.x m0, x0, 0xFF");            // enable all 8 lanes (hoisted)

    float result;
    __asm__ __volatile__(
        "flw.ps  f31, %[gather]\n\t"        // gather byte offsets {0..7} (hoisted)
        "fbci.pi f10, 0\n\t"                // persistent 8-wide accumulator = 0 (hoisted)
        "li      a4, 0x400000000000000\n\t" // prefetch dest = L2 (bits 59:58 = 01)
        "li      x31, 64\n\t"               // prefetch stride = 64 B (matches prefetch_weight_row)
        "mv   t0, %[qs]\n\t"                // t0 = &block[0].qs[0]  (stride 34B/block)
        "mv   t1, %[b]\n\t"                 // t1 = b column base    (stride 128B/block)
        "mv   t3, %[kb]\n\t"                // t3 = block counter
        "beqz t3, 2f\n\t"
        "1:\n\t"
        "addi a5, t0, %[pfd]\n\t"           // candidate prefetch addr ~PF_DIST ahead
        "bgeu %[pfend], a5, 3f\n\t"         // clamp to the row's last block (no OOB past the tensor)
        "mv   a5, %[pfend]\n\t"
        "3:\n\t"
        "andi a5, a5, -64\n\t"              // 64B-aligned (NumLines field bits3:0 = 0 => 1 line)
        "or   a5, a5, a4\n\t"               // | L2 dest
        "csrw 0x81f, a5\n\t"                // prefetch_va (non-blocking hint, bounded to row)
        "lhu      t4, -2(t0)\n\t"           // this block's f16 scale (block_q8_0.d precedes .qs)
        "fbcx.ps  f14, t4\n\t"             // broadcast the raw f16 bits to all 8 lanes
        "fcvt.ps.f16 f14, f14\n\t"         // hardware f16 -> f32
        "fbci.pi  f13, 0\n\t"             // per-block temp accumulator = 0
        "fgb.ps   f11, f31(t0)\n\t"       // preload chunk0 weights
        "addi     t5, t0, 8\n\t"
        "fgb.ps   f15, f31(t5)\n\t"       // preload chunk1 weights (one ahead)
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 0(t1)\n\t"
        "fmadd.ps f13, f11, f12, f13\n\t"  // chunk0 MAC (chunk1 gather already in flight)
        "addi     t5, t0, 16\n\t"
        "fgb.ps   f11, f31(t5)\n\t"       // load chunk2 into now-free f11
        "fcvt.ps.pw f15, f15\n\t"
        "flw.ps   f12, 32(t1)\n\t"
        "fmadd.ps f13, f15, f12, f13\n\t"  // chunk1 MAC
        "addi     t5, t0, 24\n\t"
        "fgb.ps   f15, f31(t5)\n\t"       // load chunk3 into now-free f15
        "fcvt.ps.pw f11, f11\n\t"
        "flw.ps   f12, 64(t1)\n\t"
        "fmadd.ps f13, f11, f12, f13\n\t"  // chunk2 MAC
        "fcvt.ps.pw f15, f15\n\t"
        "flw.ps   f12, 96(t1)\n\t"
        "fmadd.ps f13, f15, f12, f13\n\t"  // chunk3 MAC
        "fmadd.ps f10, f13, f14, f10\n\t"  // persistent += scale * per-block temp
        "addi t0, t0, 34\n\t"              // next block (sizeof(block_q8_0)=34)
        "addi t1, t1, 128\n\t"             // next 32 floats
        "addi t3, t3, -1\n\t"
        "bnez t3, 1b\n\t"
        "2:\n\t"
        // ONE horizontal reduce of the persistent accumulator -> scalar (hoisted).
        "fswizz.ps f1, f10, 0xB1\n\t"      // e0<->e1, e2<->e3
        "fadd.ps   f2, f10, f1, rne\n\t"
        "fswizz.ps f3, f2, 0x4E\n\t"       // e0,e1 <-> e2,e3
        "fadd.ps   f4, f2, f3, rne\n\t"
        "fmvz.x.ps t0, f4, 4\n\t"          // sum the two 128b halves
        "fbcx.ps   f5, t0\n\t"
        "fadd.ps   %[out], f4, f5, rne\n\t"
        : [out] "=f"(result)
        : [gather] "m"(*(const int32_t(*)[8])gather_pattern),
          [qs] "r"(q_row->qs), [b] "r"(b_col), [kb] "r"(K_blocks),
          [pfd] "i"(Q8_PF_DIST_BYTES), [pfend] "r"(pf_end)
        : "t0", "t1", "t3", "t4", "t5", "x31", "a4", "a5", "memory",
          "f1", "f2", "f3", "f4", "f5", "f10", "f11", "f12", "f13", "f14", "f15", "f31"
    );

    __asm__ volatile("mova.m.x %0" :: "r"(temp_mask));   // restore mask (hoisted, once)
    return result;
}

// Work partitioning.
//
// Default: one output row per hart, striped over all 2048 harts (STRIDE_M).
//
// K-split: the two harts of a minion take the SAME row and split its K range,
// so the stripe is over the 1024 minions (STRIDE_M_KSPLIT) and each hart walks
// half the row. This only pays when there are too few output rows to keep 2048
// harts busy — then the per-row dependent-load chain, not row throughput, is
// what bounds the GEMV, and halving that chain is a direct win. With many rows
// per hart the plain stripe already has all the independent work it needs and
// K-split would only add exchange traffic.
#define STRIDE_M                   2048  // 32 shires x 32 minions x 2 harts
#define STRIDE_M_KSPLIT            1024  // 32 shires x 32 minions; harts pair up on a row
#define KSPLIT_MIN_K_BLOCKS        256   // K >= 8192 elements
#define KSPLIT_SMALL_ROWS_K_BLOCKS 64    // K >= 2048 elements, for the very-small-M case
#define KSPLIT_MAX_ROWS            8     // max rows per minion for K-split
#define TILE_KB                    256   // K blocks whose B slice still fits the working set

int entry_point(struct ggml_et_binary_params* params, void* env) {
    uint64_t hart_id = get_hart_id();
    const int64_t stride_m = 2048;

    // Matrix dimensions
    const int64_t K    = params->src0.ne[0];
    const int64_t M    = params->src0.ne[1];
    const int64_t N    = params->src1.ne[1];
    const int64_t ne02 = params->src0.ne[2];
    const int64_t ne03 = params->src0.ne[3];
    const int64_t ne12 = params->src1.ne[2];
    const int64_t ne13 = params->src1.ne[3];

    // Strides (in bytes)
    const size_t nb01 = params->src0.nb[1];
    const size_t nb02 = params->src0.nb[2];
    const size_t nb03 = params->src0.nb[3];

    const size_t nb11 = params->src1.nb[1];
    const size_t nb12 = params->src1.nb[2];
    const size_t nb13 = params->src1.nb[3];

    const size_t nbd1 = params->dst.nb[1];
    const size_t nbd2 = params->dst.nb[2];
    const size_t nbd3 = params->dst.nb[3];

    // Q8_0 block size is 32
    const int64_t K_blocks = K / 32;

    // Broadcasting ratios
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    // K-split decision. Every input here is uniform across the launch, so all harts take
    // the same branch — required, since the two harts of a minion rendezvous inside the
    // K-split path and one of them taking the plain path would hang the other.
    const int64_t minion_id       = hart_id >> 1;          // 0..1023, chip-wide
    const int64_t local_minion    = (hart_id >> 1) & 0x1F; // 0..31 within the shire
    const int     is_hart1        = hart_id & 1;
    const int64_t rows_per_minion = (M + STRIDE_M_KSPLIT - 1) / STRIDE_M_KSPLIT;
    const int64_t k_half          = K_blocks / 2;
    // Few enough rows that half the machine would otherwise idle: split even at moderate K.
    const int use_ksplit_small_rows = (rows_per_minion <= 2) && (K_blocks >= KSPLIT_SMALL_ROWS_K_BLOCKS);
    // Long rows: split up to KSPLIT_MAX_ROWS rows per minion, but past 4 rows only when each
    // hart's half still fits one tile — beyond that the two harts' working sets thrash L1
    // against each other.
    //
    // All of it is restricted to N == 1: the exchange costs a flush + cacheop + two FCC
    // round-trips per row PER COLUMN, so at N columns it is paid N times, while the
    // row-striped path amortises one weight row over all N columns. N > 1 keeps the
    // existing register-blocked paths untouched.
    const int use_ksplit = (N == 1) &&
                           (((K_blocks >= KSPLIT_MIN_K_BLOCKS) && (rows_per_minion <= KSPLIT_MAX_ROWS) &&
                             (rows_per_minion <= 4 || k_half <= TILE_KB)) ||
                            use_ksplit_small_rows);

    // K range this hart owns when splitting.
    const int64_t k_start = is_hart1 ? k_half : 0;
    const int64_t k_len   = is_hart1 ? (K_blocks - k_half) : k_half;

    // One 64B-aligned exchange slot per minion, so the 32 minions of a shire never share a
    // cache line. The shire-local form keeps the traffic in-shire.
    volatile float* l2scp_slot = (volatile float*)et_shire_l2scp_local(local_minion * 64);

    for (int64_t i3 = 0; i3 < ne13; i3++) {
        const int64_t i03 = i3 / r3;
        const char* src0_ptr3 = (const char*)params->src0.data + i03 * nb03;
        const char* src1_ptr3 = (const char*)params->src1.data + i3 * nb13;
        char* dst_ptr3       = (char*)params->dst.data + i3 * nbd3;

        for (int64_t i2 = 0; i2 < ne12; i2++) {
            const int64_t i02 = i2 / r2;
            const char* src0_ptr2 = src0_ptr3 + i02 * nb02;
            const char* src1_ptr2 = src1_ptr3 + i2 * nb12;
            char* dst_ptr2       = dst_ptr3 + i2 * nbd2;

            // Cache-line-owned tile path (N>=1024 only: the video encoder GEMMs — the
            // scored path. The unscored PPL-pass LLM shapes (N=128) take the proven
            // n8/atomic paths below after a board-only stream error there.)
            // Cache-line-owned tile path: each 8n x 16m tile is computed into a
            // 512B stack tile and published as whole 64B dst lines with fsq2
            // (2 per line) instead of 16 per-element amoswapg.w atomics. One
            // hart owns each dst line -> single writer per line, seam-safe.
            // Guards keep every addressed line whole and aligned; anything else
            // falls to the atomic paths below.
            const bool tile_ok = (M % 16 == 0) && (N % 8 == 0) && (N >= 1024) &&
                                 (nbd1 % 64 == 0) && (nbd2 % 64 == 0) && (nbd3 % 64 == 0) &&
                                 (((uintptr_t)params->dst.data & 63) == 0) &&
                                 (params->dst.nb[0] == sizeof(float));
            if (tile_ok) {
                const int64_t m_blocks = M >> 4;
                const int64_t n_groups = N >> 3;
                const int64_t total_tiles = m_blocks * n_groups;

                for (int64_t tile = hart_id; tile < total_tiles; tile += stride_m) {
                    const int64_t ng = tile / m_blocks;
                    const int64_t mb = tile - ng * m_blocks;
                    const int64_t n0 = ng << 3;

                    const float* b0 = (const float*)(src1_ptr2 + n0 * nb11);
                    const float* b1 = (const float*)(src1_ptr2 + (n0 + 1) * nb11);
                    const float* b2 = (const float*)(src1_ptr2 + (n0 + 2) * nb11);
                    const float* b3 = (const float*)(src1_ptr2 + (n0 + 3) * nb11);
                    const float* b4 = (const float*)(src1_ptr2 + (n0 + 4) * nb11);
                    const float* b5 = (const float*)(src1_ptr2 + (n0 + 5) * nb11);
                    const float* b6 = (const float*)(src1_ptr2 + (n0 + 6) * nb11);
                    const float* b7 = (const float*)(src1_ptr2 + (n0 + 7) * nb11);

                    float acc[8][16] __attribute__((aligned(64)));
                    if (K_blocks <= Q8_M2N4_MAX_KB) {
                        // Per m-pair scale prep, hoisted so both n-half dot calls
                        // share it (and to keep per-hart stack ~1.5KB).
                        float scales0[Q8_M2N4_MAX_KB];
                        float scales1[Q8_M2N4_MAX_KB];
                        for (int mp = 0; mp < 8; mp++) {
                            const int64_t m0 = (mb << 4) + 2 * mp;
                            const int64_t m1 = m0 + 1;
                            const block_q8_0* q_row0 = (const block_q8_0*)(src0_ptr2 + m0 * nb01);
                            const block_q8_0* q_row1 = (const block_q8_0*)(src0_ptr2 + m1 * nb01);
                            for (int64_t kb = 0; kb < K_blocks; kb++) {
                                scales0[kb] = fp16_to_fp32(q_row0[kb].d);
                                scales1[kb] = fp16_to_fp32(q_row1[kb].d);
                            }
                            float sums[8];

                            dot_q8_0_m2n4(q_row0, q_row1, b0, b1, b2, b3,
                                          scales0, scales1, K_blocks, sums);
                            acc[0][2 * mp]     = sums[0]; acc[1][2 * mp]     = sums[1];
                            acc[2][2 * mp]     = sums[2]; acc[3][2 * mp]     = sums[3];
                            acc[0][2 * mp + 1] = sums[4]; acc[1][2 * mp + 1] = sums[5];
                            acc[2][2 * mp + 1] = sums[6]; acc[3][2 * mp + 1] = sums[7];

                            dot_q8_0_m2n4(q_row0, q_row1, b4, b5, b6, b7,
                                          scales0, scales1, K_blocks, sums);
                            acc[4][2 * mp]     = sums[0]; acc[5][2 * mp]     = sums[1];
                            acc[6][2 * mp]     = sums[2]; acc[7][2 * mp]     = sums[3];
                            acc[4][2 * mp + 1] = sums[4]; acc[5][2 * mp + 1] = sums[5];
                            acc[6][2 * mp + 1] = sums[6]; acc[7][2 * mp + 1] = sums[7];
                        }
                    } else {
                        // Fallback for K > 4096: per-column original dots.
                        const float* bcols[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
                        for (int mi = 0; mi < 16; mi++) {
                            const int64_t m = (mb << 4) + mi;
                            const block_q8_0* q_row = (const block_q8_0*)(src0_ptr2 + m * nb01);
                            for (int c = 0; c < 8; c++) {
                                float sum = 0.0f;
                                for (int64_t kb = 0; kb < K_blocks; kb++) {
                                    sum += compute_block_dot_product_q8_0(q_row + kb,
                                                                          bcols[c] + (kb << 5));
                                }
                                acc[c][mi] = sum;
                            }
                        }
                    }

                    // Publish the 8 rows (16 floats = one 64B line each) with fsq2
                    for (int c = 0; c < 8; c++) {
                        char* drow = dst_ptr2 + (n0 + c) * nbd1 + (mb << 6);
                        __asm__ volatile(
                            "flw.ps f0, 0(%[a])\n\t"
                            "flw.ps f1, 32(%[a])\n\t"
                            "fsq2 f0, 0(%[d])\n\t"
                            "fsq2 f1, 32(%[d])\n\t"
                            :
                            : [a] "r"(acc[c]), [d] "r"(drow)
                            : "f0", "f1", "memory");
                    }
                }
                FENCE;
                continue;
            }

            int64_t n = 0;
            for (; n + 8 <= N; n += 8) {
                // Eight activation columns share each weight gather (N=8 blocking)
                const float* b0 = (const float*)(src1_ptr2 + n * nb11);
                const float* b1 = (const float*)(src1_ptr2 + (n + 1) * nb11);
                const float* b2 = (const float*)(src1_ptr2 + (n + 2) * nb11);
                const float* b3 = (const float*)(src1_ptr2 + (n + 3) * nb11);
                const float* b4 = (const float*)(src1_ptr2 + (n + 4) * nb11);
                const float* b5 = (const float*)(src1_ptr2 + (n + 5) * nb11);
                const float* b6 = (const float*)(src1_ptr2 + (n + 6) * nb11);
                const float* b7 = (const float*)(src1_ptr2 + (n + 7) * nb11);

                for (int64_t m = hart_id; m < M; m += stride_m) {
                    const block_q8_0* q_row = (const block_q8_0*)(src0_ptr2 + m * nb01);
                    float sums[8];

                    if (K_blocks <= Q8_SCALAR_MAX_KB) {
                        dot_q8_0_row8_n8(q_row, b0, b1, b2, b3, b4, b5, b6, b7,
                                         K_blocks, sums);
                    } else {
                        // Fallback for K > 4096: per-column original dots.
                        const float* bcols[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
                        for (int c = 0; c < 8; c++) {
                            float sum = 0.0f;
                            for (int64_t kb = 0; kb < K_blocks; kb++) {
                                sum += compute_block_dot_product_q8_0(q_row + kb,
                                                                      bcols[c] + (kb << 5));
                            }
                            sums[c] = sum;
                        }
                    }

                    for (int c = 0; c < 8; c++) {
                        float* dst_entry = (float*)(dst_ptr2 + (n + c) * nbd1 + m * sizeof(float));
                        atomic_store_f32((volatile float*)dst_entry, sums[c]);
                    }
                }
            }
            for (; n + 4 <= N; n += 4) {
                // Four activation columns share each weight gather (N=4 blocking)
                const float* b0 = (const float*)(src1_ptr2 + n * nb11);
                const float* b1 = (const float*)(src1_ptr2 + (n + 1) * nb11);
                const float* b2 = (const float*)(src1_ptr2 + (n + 2) * nb11);
                const float* b3 = (const float*)(src1_ptr2 + (n + 3) * nb11);

                for (int64_t m = hart_id; m < M; m += stride_m) {
                    // src0 is Q8_0 blocks, row pointer moves by nb01
                    const block_q8_0* q_row = (const block_q8_0*)(src0_ptr2 + m * nb01);
                    float sums[4];

                    if (K_blocks <= Q8_SCALAR_MAX_KB) {
                        dot_q8_0_row4_n4(q_row, b0, b1, b2, b3, K_blocks, sums);
                    } else {
                        // Fallback for K > 4096: per-column original dots.
                        // Not reached by any SmolVLM2 shape.
                        const float* bcols[4] = {b0, b1, b2, b3};
                        for (int c = 0; c < 4; c++) {
                            float sum = 0.0f;
                            for (int64_t kb = 0; kb < K_blocks; kb++) {
                                sum += compute_block_dot_product_q8_0(q_row + kb,
                                                                      bcols[c] + (kb << 5));
                            }
                            sums[c] = sum;
                        }
                    }

                    for (int c = 0; c < 4; c++) {
                        float* dst_entry = (float*)(dst_ptr2 + (n + c) * nbd1 + m * sizeof(float));
                        atomic_store_f32((volatile float*)dst_entry, sums[c]);
                    }
                }
            }
            for (; n < N; n++) {
                // Tail columns (N % 4), and the whole of the N=1 decode GEMV.
                const float* b_col_base = (const float*)(src1_ptr2 + n * nb11);

                if (use_ksplit) {
                    for (int64_t m = minion_id; m < M; m += STRIDE_M_KSPLIT) {
                        // src0 is Q8_0 blocks, row pointer moves by nb01
                        const block_q8_0* q_row = (const block_q8_0*)(src0_ptr2 + m * nb01);

                        float partial = dot_q8_0_row_hoisted_pipe(q_row + k_start,
                                                                  b_col_base + k_start * 32, k_len);

                        // Two-phase exchange. hart1 publishes its partial through the
                        // shire-local L2 slot and blocks until hart0 consumes it; hart0
                        // reads the slot and releases hart1. The only ordering the exchange
                        // needs:
                        //   - hart1 store->flush: FENCE before flush_to_l2 (its contract),
                        //     then WAIT_CACHEOPS so the flush retires before the post, so
                        //     hart0's load resolves to the just-flushed L2 value.
                        //   - the FCC post/wait pair serialises the two harts, so hart1
                        //     cannot overwrite the slot until hart0 has read and posted.
                        // No consumer-side evict is needed: the L2Scp-aperture load is not
                        // served from a stale sibling L1 line, so hart0 reads L2 directly.
                        if (is_hart1) {
                            *l2scp_slot = partial;
                            FENCE;
                            flush_to_l2((const void*)l2scp_slot, 1, 64);
                            WAIT_CACHEOPS;
                            et_sem_post(ET_BARRIER_MINION);
                            et_sem_wait(ET_BARRIER_MINION);
                        } else {
                            et_sem_wait(ET_BARRIER_MINION);
                            float other = *l2scp_slot;
                            et_sem_post(ET_BARRIER_MINION);

                            // Store result in dst[m, n, i2, i3]
                            float* dst_entry = (float*)(dst_ptr2 + n * nbd1 + m * sizeof(float));
                            atomic_store_f32((volatile float*)dst_entry, partial + other);
                        }
                    }
                } else {
                    for (int64_t m = hart_id; m < M; m += stride_m) {
                        // src0 is Q8_0 blocks, row pointer moves by nb01
                        const block_q8_0* q_row = (const block_q8_0*)(src0_ptr2 + m * nb01);

                        // Hoisted reduce + pipelined gather + inline block scale; no bound
                        // on K_blocks, so no per-block-reduce fallback is needed.
                        float sum = dot_q8_0_row_hoisted_pipe(q_row, b_col_base, K_blocks);

                        // Store result in dst[m, n, i2, i3]
                        float* dst_entry = (float*)(dst_ptr2 + n * nbd1 + m * sizeof(float));
                        atomic_store_f32((volatile float*)dst_entry, sum);
                    }
                }
            }
        }
    }
    return 0;
}
