//******************************************************************************
// Bare Metal CONT F32 Kernel
// Converts non-contiguous tensors to contiguous memory layout
//
//******************************************************************************

#include <stdint.h>
#include <stdbool.h>
#include <assert.h>
#include "ggml_tensor.h"
#include "platform.h"

#define CACHE_LINE_F32_ELEMS 16   // 64B cache line / 4B float

struct ggml_et_cont_params {
    struct ggml_tensor src0;     // F32 input tensor (non-contiguous)
    struct ggml_tensor dst;      // F32 output tensor (contiguous)
};

// Copy exactly one 64B cache line (16 F32) src->dst with wide flq2/fsq2 loads/stores.
// flq2/fsq2 are the globally-publishing store path used for cache-aligned, thread-disjoint
// dst on the non-coherent ET-SoC1 (mirrors set_rows_f32.c): a plain fsw.ps store lands in
// L1 and is NOT visible to a cross-shire reader, so it cannot replace this. `src` must be
// 32B-loadable; `dst` is a whole cache line owned solely by this hart.
static inline void copy_cacheline_f32(float* dst, const float* src) {
    __asm__ volatile(
        "flq2 f0, 0(%[src]) \n\t"
        "flq2 f1, 32(%[src]) \n\t"
        "fsq2 f0, 0(%[dst]) \n\t"
        "fsq2 f1, 32(%[dst]) \n\t"
        :
        : [src] "r"(src), [dst] "r"(dst)
        : "f0", "f1", "memory"
    );
}

int entry_point(struct ggml_et_cont_params* params, void* env) {
    kernel_environment_t* kernel_env = (kernel_environment_t*)env;

    if (!kernel_env) {
        return -1;
    }

    int thread_id = get_relative_thread_id(kernel_env->shire_mask);
    int num_threads = get_num_threads(kernel_env->shire_mask);

    if (thread_id < 0) {
        return 0;
    }

    if (params == 0 || ((uint64_t)params & 0x7) != 0) {
        return -1; // Invalid pointer
    }

    struct ggml_tensor* src0 = &params->src0;  // Non-contiguous input
    struct ggml_tensor* dst = &params->dst;    // Contiguous output

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return -1; // Unsupported type combination
    }

    float* src0_data = (float*)src0->data;
    float* dst_data = (float*)dst->data;

    if (!src0_data || !dst_data) {
        return -1; // Null data pointer
    }

    // Verify total element count matches (CONT can reshape dimensions)
    const int64_t src_elements = src0->ne[0] * src0->ne[1] * src0->ne[2] * src0->ne[3];
    const int64_t dst_elements = dst->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];
    if (src_elements != dst_elements) {
        return -1;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];

    const int64_t nb00 = src0->nb[0];
    const int64_t nb01 = src0->nb[1];
    const int64_t nb02 = src0->nb[2];
    const int64_t nb03 = src0->nb[3];

    const int64_t total_rows = ne01 * ne02 * ne03;
    const bool cache_aligned = (ne00 >= CACHE_LINE_F32_ELEMS) && (ne00 % CACHE_LINE_F32_ELEMS == 0);
    const bool src_contig    = (nb00 == (int64_t)sizeof(float));

    if (cache_aligned) {
        // Each dst row is a whole number of 64B lines. Distribute whole cache lines across
        // harts so every hart owns complete, disjoint lines -> no cross-shire false sharing
        // on the non-coherent HW, so the flq2/fsq2 stores are safe without global atomics.
        const int64_t cls_per_row    = ne00 / CACHE_LINE_F32_ELEMS;
        const int64_t total_cls      = total_rows * cls_per_row;
        const int64_t cls_per_thread = (total_cls + num_threads - 1) / num_threads;
        const int64_t my_start       = (int64_t)thread_id * cls_per_thread;
        int64_t       my_end         = my_start + cls_per_thread;
        if (my_end > total_cls) my_end = total_cls;
        if (my_start >= total_cls) return 0;

        for (int64_t cl = my_start; cl < my_end; cl++) {
            const int64_t row_flat  = cl / cls_per_row;
            const int64_t cl_in_row = cl % cls_per_row;

            const int64_t i01 = row_flat % ne01;
            const int64_t tmp = row_flat / ne01;
            const int64_t i02 = tmp % ne02;
            const int64_t i03 = tmp / ne02;

            float* dst_cl = dst_data + row_flat * ne00 + cl_in_row * CACHE_LINE_F32_ELEMS;
            const char* src_row = (const char*)src0_data + i01*nb01 + i02*nb02 + i03*nb03;
            const int64_t i00_base = cl_in_row * CACHE_LINE_F32_ELEMS;

            if (src_contig) {
                // Contiguous source run: load the line straight from the source view.
                copy_cacheline_f32(dst_cl, (const float*)(src_row + i00_base * nb00));
            } else {
                // Strided source (e.g. the V-transpose cont): gather one line into an
                // aligned buffer, then publish it with the same wide store.
                float buf[CACHE_LINE_F32_ELEMS] __attribute__((aligned(64)));
                for (int k = 0; k < CACHE_LINE_F32_ELEMS; k++) {
                    buf[k] = *(const float*)(src_row + (i00_base + k) * nb00);
                }
                copy_cacheline_f32(dst_cl, buf);
            }
        }
    } else {
        // Non-cache-aligned dst. Not emitted by the SmolVLM2 graph (supports_op requires
        // nb[1]%64==0 -> ne00%16==0), kept as a correct fallback: rows across harts, and
        // amoswapg.w bypasses local caches so partial-line writes stay race-free on the
        // non-coherent HW without owning whole lines.
        const int64_t rows_per_thread = (ne01 + num_threads - 1) / num_threads;
        const int64_t start_row = (int64_t)thread_id * rows_per_thread;
        int64_t end_row = start_row + rows_per_thread;
        if (end_row > ne01) end_row = ne01;
        if (start_row >= ne01) return 0;

        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                const int64_t dst_linear_base = i03 * ne02 * ne01 * ne00 + i02 * ne01 * ne00;
                for (int64_t i01 = start_row; i01 < end_row; i01++) {
                    volatile float* dst_row = (volatile float*)&dst_data[dst_linear_base + i01 * ne00];
                    const char* src_row = (const char*)src0_data + i01*nb01 + i02*nb02 + i03*nb03;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        atomic_store_f32(&dst_row[i00], *(const float*)(src_row + i00*nb00));
                    }
                }
            }
        }
    }

    return 0;
}
