//******************************************************************************
// Uberkernel — one launch runs a whole run of graph ops
//
// The host normally issues one kernelLaunch per graph node. At N=1 decode that
// is ~347 launches per token, and the per-launch dispatch ceremony (H2D of the
// params, kernel start, chip-wide completion barrier, host round-trip) costs
// more than the arithmetic it wraps. The uberkernel replaces that run of
// launches with a single launch carrying an instruction array: the harts stay
// resident and walk the ops themselves, separated only by an on-device global
// barrier instead of a host round-trip.
//
// Each supported kernel is compiled into this ELF as its own translation unit
// from the same source with the same flags, differing only by
// -Dentry_point=<kernel>_entry. That is a recompile, not a copy of the
// standalone ELF's bytes: linked here the compiler schedules the integer
// scaffolding slightly differently. The arithmetic is unaffected — the FP
// instruction mix of mul_mat_Q8_0 is identical in both (167 fmadd.ps,
// 130 flw.ps, 102 fadd.ps), so the K-split dot is the validated one.
//
// An op that is NOT in UBERKERNEL_SUPPORTED_KERNELS is not broken: the host
// flushes the accumulated segment and launches that op on its own, which is
// correct, just unfused.
//******************************************************************************

#include "ggml-et-uberkernel-common.h"
#include "ggml-et-uberkernel-kernel-map.h"
#include "ggml_tensor.h"
#include "platform.h"

#include <stdint.h>

// Parameter structs of the dispatched kernels. Only the pointer type matters
// here — the bytes in the blob were laid out by the host to match exactly what
// the standalone launch would have passed, so the dispatcher never inspects
// them. Declaring them opaque keeps this file from having to track the layout
// of every kernel's arguments.
struct ggml_et_glu_params;
struct ggml_et_rope_params;
struct ggml_et_rms_norm_mul_params;
struct ggml_et_softmax_params;
struct ggml_et_set_rows_params;
struct ggml_et_cont_params;
struct ggml_et_mul_mat_group_params;

// Renamed entry points of the kernels linked into this ELF. Each signature
// must match the entry_point() of the corresponding et-kernels/src/<name>.c in
// THIS tree — upstream's kernels take different structs for some ops.
extern int el_map_f32_entry(struct ggml_et_binary_params *, void *);
extern int glu_f32_entry(struct ggml_et_glu_params *, void *);
extern int rope_f32_entry(struct ggml_et_rope_params *, void *);
extern int rms_norm_mul_f32_entry(struct ggml_et_rms_norm_mul_params *, void *);
extern int softmax_f32_entry(struct ggml_et_softmax_params *, void *);
extern int set_rows_f32_entry(struct ggml_et_set_rows_params *, void *);
extern int cont_f16_entry(struct ggml_et_cont_params *, void *);
extern int mul_mat_f16_entry(struct ggml_et_binary_params *, void *);
extern int mul_mat_Q8_0_entry(struct ggml_et_binary_params *, void *);
extern int mul_mat_Q8_0_group_entry(struct ggml_et_mul_mat_group_params *, void *);

//******************************************************************************
// Cross-shire barrier
//
// Standalone launches are separated by the runtime's own chip-wide barrier.
// Inside the uberkernel nothing separates two ops, so the dispatcher must
// supply that barrier itself or op i+1 starts reading op i's output while
// other shires are still writing it.
//
// Algorithm: FLB elects one hart per shire; the elected harts count themselves
// in via a global atomic; the last shire to arrive resets the counter and fans
// FCC_1 credits out to every shire, releasing everyone.
//
// Uses FLB 0 and FCC_1. Kernels use FCC_0 for their intra-minion semaphores
// (platform.h et_sem_post/wait), so the two do not collide.
//******************************************************************************

#ifndef SHIRE_MASTER
#    define SHIRE_MASTER 32
#endif

// Cache-line aligned so the counter never shares a line with anything else, and pinned to
// .data: linker.ld marks .bss NOLOAD, so nothing writes the zeros onto the device and a
// counter living there comes up holding whatever that memory already held. With a garbage
// counter no hart ever observes prev == num_active_shires - 1, the release fan-out never
// runs, and every hart blocks in fcc_consume. -fno-zero-initialized-in-bss is set on this
// target but was verified NOT to move this array (nm showed it in .bss, .data empty), so
// the section is pinned explicitly.
static uint32_t __attribute__((aligned(64), section(".data"))) uber_barrier_count[64 / sizeof(uint32_t)] = { 0 };

// Global atomic add, returns the previous value. amoaddg.w goes through the
// NoC coherence fabric, so it is chip-wide atomic (a plain amoadd.w is not).
static inline uint32_t __attribute__((always_inline)) uber_global_add_w(volatile void * addr, uint32_t val) {
    uint32_t ret;
    __asm__ __volatile__("amoaddg.w %0, %1, (%2)" : "=r"(ret) : "r"(val), "r"(addr) : "memory");
    return ret;
}

static inline uint32_t __attribute__((always_inline)) uber_global_swap_w(volatile void * addr, uint32_t val) {
    uint32_t ret;
    __asm__ __volatile__("amoswapg.w %0, %1, (%2)" : "=r"(ret) : "r"(val), "r"(addr) : "memory");
    return ret;
}

// shire_mask must be the launch's own shire mask: every participating shire
// contributes exactly one arrival, and the release only fires once all of them
// are in. A mask claiming more shires than actually run deadlocks.
static inline void __attribute__((always_inline)) uber_barrier_global(uint64_t shire_mask) {
    const uint64_t num_active_shires = (uint64_t) manual_popcountll(shire_mask);
    // The master shire hosts only half as many minions as a compute shire, so
    // the FLB match count differs.
    const uint64_t shire_id       = get_shire_id();
    const uint32_t harts_in_shire = (shire_id == SHIRE_MASTER) ?
                                        (SOC_MINIONS_PER_SHIRE / 2) * NUM_HARTS_PER_MINION :
                                        SOC_MINIONS_PER_SHIRE * NUM_HARTS_PER_MINION;

    if (flbarrier(0, harts_in_shire - 1)) {
        // One hart per shire reaches here.
        if (uber_global_add_w(uber_barrier_count, 1) == num_active_shires - 1) {
            uber_global_swap_w(uber_barrier_count, 0);
            // The reset must be visible at the fabric before any hart it is
            // about to release can reach the NEXT barrier's amoaddg.w. Without
            // this the counter can still hold the old value when the next round
            // starts, so no hart ever observes prev == num_active_shires - 1 and
            // the release never fires: permanent deadlock.
            FENCE;
            // Credit ONLY the shires this launch owns. A credit sent to a shire outside the
            // mask is not discarded: it persists in that shire's FCC_1 counter, and the next
            // kernel scheduled there consumes it as its own arrival and proceeds early. On a
            // board shared with other teams that is their run we would be corrupting, not
            // ours. Shire 32 is the master shire, whose MasterMinion firmware consumes FCC_1
            // itself, so a blind 0..32 loop injects a credit straight into firmware's channel.
            // Iterating the mask also keeps arrivals and releases balanced by construction.
            for (uint64_t sid = 0; sid < 64; sid++) {
                if (!((shire_mask >> sid) & 1ULL)) {
                    continue;
                }
                fcc_send(sid, THREAD_0, FCC_1, 0xFFFFFFFF);
                fcc_send(sid, THREAD_1, FCC_1, 0xFFFFFFFF);
            }
        }
    }

    fcc_consume(FCC_1);
}

//******************************************************************************
// Publishing an op's output
//
// L1 and L2 are both incoherent on ET-SoC-1 (L2 is per-shire), and the kernels
// write dst with plain fsw.ps, which does not propagate past the writing
// shire's caches. What makes a standalone launch's output readable chip-wide is
// therefore not the stores but the runtime's post-kernel cleanup, which evicts
// L1+L2 everywhere. Fusing ops into one launch deletes that step, so each op
// whose result a later op in the same segment reads must publish it here.
//
// The publish is a single eviction sweep of the dst range executed by EVERY
// hart, which is both halves of the protocol at once: on the shire that owns a
// dirty line the eviction writes it back to L3, and on every other shire it
// drops whatever stale copy that shire was holding. After the sweep no cache
// anywhere holds the range and L3 holds the merged result, so the next reader
// necessarily misses and fetches it.
//
// Ordering:
//   FENCE            - this hart's stores are in its cache before it evicts.
//   evict + WAIT     - this hart's writebacks/invalidations have completed.
//   barrier          - every OTHER hart's have too. Supplied by the barrier at
//                      the top of the next loop iteration, which every hart
//                      reaches before any of them starts the consuming op.
// Nothing between the sweep and that barrier touches the published range, so no
// hart can re-cache the stale copy it just dropped.
//
// (Two harts writing different bytes of the SAME line would still lose one of
// the writebacks, but that hazard is not introduced here: the standalone path
// evicts the same lines from the same shires, so any op that survives today
// partitions dst on line boundaries already.)
//******************************************************************************

// Evict nlines lines starting at addr past L2 (dest=10 in EvictVA bits 59:58),
// so the next load goes to L3/DRAM. nlines is a 4-bit field — never > 16.
static inline void __attribute__((always_inline)) uber_evict_past_l2(const void * addr,
                                                                     uint64_t     nlines,
                                                                     uint64_t     stride) {
    uint64_t csr_val = (0x2ULL << 58) | ((uint64_t) addr & 0xFFFFFFFFFFC0ULL) | ((nlines - 1) & 0xF);
    uint64_t x31_val = stride & 0xFFFFFFFFFFC0ULL;

    __asm__ __volatile__(
        "mv x31, %[x31]\n"
        "csrw 0x89F, %[val]\n"
        :
        : [x31] "r"(x31_val), [val] "r"(csr_val)
        : "x31", "memory");
}

// Issues the evictions for one range. No WAIT_CACHEOPS: the caller waits once
// after queueing every range of the instruction.
static void uber_evict_region(uint64_t addr, uint64_t bytes) {
    if (!addr || bytes == 0) {
        return;
    }

    const uint64_t CL     = 64;
    uint64_t       base   = addr & ~(CL - 1);
    uint64_t       end    = (addr + bytes + CL - 1) & ~(CL - 1);
    uint64_t       nlines = (end - base) / CL;

    // nlines lands in a 4-bit field, so at most 16 lines per instruction.
    for (uint64_t off = 0; off < nlines; off += 16) {
        uint64_t batch = nlines - off;
        if (batch > 16) {
            batch = 16;
        }
        uber_evict_past_l2((const void *) (base + off * CL), batch, CL);
    }
}

int entry_point(struct ggml_et_uberkernel_params * params, void * env) {
    kernel_environment_t * kernel_env = (kernel_environment_t *) env;

    if (!kernel_env || !params) {
        return -1;
    }

    struct ggml_et_uberkernel_inst * insts       = (struct ggml_et_uberkernel_inst *) (uintptr_t) params->insts;
    uint8_t *                        params_blob = (uint8_t *) (uintptr_t) params->params_blob;

    if (!insts || !params_blob || params->inst_stride < sizeof(struct ggml_et_uberkernel_inst)) {
        return -1;
    }

    // First non-zero kernel return, reported after the whole stream has been
    // walked. See the latch at the bottom of the loop for why we cannot bail early.
    int first_rc = 0;

    for (uint32_t i = 0; i < params->num_insts; ++i) {
        struct ggml_et_uberkernel_inst * inst =
            (struct ggml_et_uberkernel_inst *) ((uint8_t *) insts + (i * params->inst_stride));
        void * inst_params = params_blob + inst->params_offset;
        int    rc          = -1;

        // Separates this op from the previous one exactly as the runtime's
        // inter-launch barrier would.
        uber_barrier_global(kernel_env->shire_mask);

        switch (inst->kernel_id) {
            case GGML_ET_UBERKERNEL_KERNEL_EL_MAP_F32:
                {
                    rc = el_map_f32_entry((struct ggml_et_binary_params *) inst_params, env);
                    break;
                }
            case GGML_ET_UBERKERNEL_KERNEL_GLU_F32:
                {
                    rc = glu_f32_entry((struct ggml_et_glu_params *) inst_params, env);
                    break;
                }
            case GGML_ET_UBERKERNEL_KERNEL_ROPE_F32:
                {
                    rc = rope_f32_entry((struct ggml_et_rope_params *) inst_params, env);
                    break;
                }
            case GGML_ET_UBERKERNEL_KERNEL_RMS_NORM_MUL_F32:
                {
                    rc = rms_norm_mul_f32_entry((struct ggml_et_rms_norm_mul_params *) inst_params, env);
                    break;
                }
            case GGML_ET_UBERKERNEL_KERNEL_SOFTMAX_F32:
                {
                    rc = softmax_f32_entry((struct ggml_et_softmax_params *) inst_params, env);
                    break;
                }
            case GGML_ET_UBERKERNEL_KERNEL_SET_ROWS_F32:
                {
                    rc = set_rows_f32_entry((struct ggml_et_set_rows_params *) inst_params, env);
                    break;
                }
            case GGML_ET_UBERKERNEL_KERNEL_CONT_F16:
                {
                    rc = cont_f16_entry((struct ggml_et_cont_params *) inst_params, env);
                    break;
                }
            case GGML_ET_UBERKERNEL_KERNEL_MUL_MAT_F16:
                {
                    rc = mul_mat_f16_entry((struct ggml_et_binary_params *) inst_params, env);
                    break;
                }
            case GGML_ET_UBERKERNEL_KERNEL_MUL_MAT_Q8_0:
                {
                    rc = mul_mat_Q8_0_entry((struct ggml_et_binary_params *) inst_params, env);
                    break;
                }
            case GGML_ET_UBERKERNEL_KERNEL_MUL_MAT_Q8_0_GROUP:
                {
                    rc = mul_mat_Q8_0_group_entry((struct ggml_et_mul_mat_group_params *) inst_params, env);
                    break;
                }

            default:
                // Unknown id is uniform across harts (it is read from the same
                // instruction word), so every hart leaves the loop together.
                first_rc = -1;
                i        = params->num_insts;
                continue;
        }

        // Publish the outputs a later instruction in this segment reads back.
        // Not conditional on rc: publish_mask comes from the instruction word,
        // so every hart makes the same decision and stays on the same barrier
        // sequence even when one of them failed.
        if (inst->publish_mask) {
            FENCE;
            for (uint32_t d = 0; d < inst->num_dst && d < GGML_ET_UBERKERNEL_MAX_DST; ++d) {
                if ((inst->publish_mask >> d) & 1u) {
                    uber_evict_region(inst->dst[d].addr, inst->dst[d].bytes);
                }
            }
            WAIT_CACHEOPS;
        }

        // NOT `return rc`. Some kernels fail on a per-hart, data-dependent
        // condition (set_rows_f32 returns -1 only for the hart that owns an
        // out-of-range row). If that hart returned here while its peers walked
        // on, the peers would block forever in the next barrier's
        // fcc_consume(FCC_1) and the launch would never complete — a chip-wide
        // deadlock that wedges the card for whoever runs next, not just us.
        // Latching instead keeps every hart on the identical barrier sequence;
        // the remaining ops compute garbage, but the graph is already failed
        // and the host discards it.
        if (rc != 0 && first_rc == 0) {
            first_rc = rc;
        }
    }

    return first_rc;
}
