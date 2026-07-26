//******************************************************************************
// Bare Metal grouped Q8_0 MUL_MAT kernel
//
// Runs a group of independent Q8_0 mul_mats that share one activation operand in a
// SINGLE kernel launch. In llama decode the graph emits such groups twice per layer:
// the Q/K/V projections and the FFN gate/up projections. They read the same normed
// hidden vector, write disjoint outputs, and have no dependency on one another, so
// they need no barrier between them and can be issued as one launch instead of N.
//
// Each sub-matmul executes exactly the code it would have executed on its own, so the
// result is bit-identical to the separate launches. What is saved is the per-launch
// dispatch ceremony and the full-chip barrier that separates consecutive launches.
//******************************************************************************

#include <stdint.h>
#include "ggml_tensor.h"
#include "platform.h"

// The single-matmul kernel is reused verbatim: including it here renames only its entry
// symbol, so the board-validated dot, its K-split and its hart partitioning are shared
// with the standalone mul_mat_Q8_0.elf rather than duplicated.
// In the uberkernel build entry_point is already defined on the command line to
// this kernel's renamed entry (mul_mat_Q8_0_group_entry); push/pop keeps that
// definition intact across the include instead of dropping it, which would
// leave our own entry below named `entry_point` and collide at link time.
#pragma push_macro("entry_point")
#undef entry_point
#define entry_point mul_mat_q8_0_single
#include "mul_mat_Q8_0.c"
#undef entry_point
#pragma pop_macro("entry_point")

#define ET_MUL_MAT_GROUP_MAX 3

struct ggml_et_mul_mat_group_params {
    int32_t n_mats;                                  // 2 (gate/up, K/V) or 3 (Q/K/V)
    int32_t reserved;                                // keep the tensor array 8B-aligned
    struct ggml_tensor src0[ET_MUL_MAT_GROUP_MAX];   // weights, one per sub-matmul
    struct ggml_tensor src1;                         // the shared activation
    struct ggml_tensor dst[ET_MUL_MAT_GROUP_MAX];    // outputs, disjoint
};

int entry_point(struct ggml_et_mul_mat_group_params* params, void* env) {
    if (params == 0 || ((uint64_t)params & 0x7) != 0) {
        return -1; // Invalid pointer
    }

    const int32_t n_mats = params->n_mats;
    if (n_mats < 1 || n_mats > ET_MUL_MAT_GROUP_MAX) {
        return -1;
    }

    // Every hart walks the group in the same order and runs the same number of
    // sub-matmuls. That is what keeps the two harts of a minion in step: the K-split
    // path rendezvouses per row through a counting semaphore, so both harts must issue
    // an identical sequence of post/wait pairs. The K-split decision is a function of
    // the sub-matmul's own shape, which is uniform across harts, so both take the same
    // branch for every group member.
    for (int32_t g = 0; g < n_mats; g++) {
        struct ggml_et_binary_params sub;
        sub.src0 = params->src0[g];
        sub.src1 = params->src1;
        sub.dst  = params->dst[g];

        const int rc = mul_mat_q8_0_single(&sub, env);
        if (rc != 0) {
            return rc;
        }
    }

    return 0;
}
