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
// Input eviction
//
// L1 and L2 are both incoherent on ET-SoC-1 (L2 is per-shire). Between two
// standalone launches the runtime handles that; inside the uberkernel a shire
// can still be holding a stale copy of a buffer another shire has just
// rewritten. Ops whose inputs are produced by an immediately preceding op in
// the same segment must therefore evict those inputs before reading them.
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

static void uber_evict_region(const void * addr, uint64_t bytes) {
    if (!addr || bytes == 0) {
        return;
    }

    const uint64_t CL     = 64;
    uint64_t       base   = (uint64_t) addr & ~(CL - 1);
    uint64_t       end    = ((uint64_t) addr + bytes + CL - 1) & ~(CL - 1);
    uint64_t       nlines = (end - base) / CL;

    for (uint64_t off = 0; off < nlines; off += 16) {
        uint64_t batch = nlines - off;
        if (batch > 16) {
            batch = 16;
        }
        uber_evict_past_l2((const void *) (base + off * CL), batch, CL);
    }
    WAIT_CACHEOPS;
}

// Prefix of the parameter blocks we need to read addresses out of. Only the
// leading tensors are named; the dispatcher never touches whatever follows.
struct uber_two_src_prefix {
    struct ggml_tensor src0;
    struct ggml_tensor src1;
};

static inline uint64_t tensor_bytes(const struct ggml_tensor * t) {
    return (uint64_t) t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3] * t->nb[0];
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

    // Derived from the launch's own mask rather than assuming a full chip, so
    // the barrier still completes when the host launches on a subset of shires
    // (and under sys-emu, which models fewer).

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
                    // The normed hidden state and the weight row are read by
                    // every shire right after another op wrote them; without
                    // this a shire can read its own stale L2 copy.
                    struct uber_two_src_prefix * p = (struct uber_two_src_prefix *) inst_params;
                    uber_evict_region(p->src0.data, tensor_bytes(&p->src0));
                    uber_evict_region(p->src1.data, tensor_bytes(&p->src1));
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
                return -1;
        }

        if (rc != 0) {
            return rc;
        }
    }

    return 0;
}
