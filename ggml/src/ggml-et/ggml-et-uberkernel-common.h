#pragma once

// Layout shared between the host (ggml-et-kernels.cpp, which builds the
// instruction stream) and the device dispatcher (et-kernels/src/uberkernel.c,
// which walks it). Any change here must be made on both sides at once.

#include <stdint.h>

// Widest dst fan-out of any fusable kernel (mul_mat_Q8_0_group writes three).
#define GGML_ET_UBERKERNEL_MAX_DST 3

// Address extent of one output tensor, as the host computed it from ggml_nbytes.
struct ggml_et_uberkernel_range {
    uint64_t addr;
    uint32_t bytes;
    uint32_t reserved;
};

// One fused op. params_offset indexes into the params blob that is uploaded
// alongside the instruction array; the bytes there are exactly the parameter
// struct the standalone kernel launch would have received.
//
// dst[] carries the ranges this op writes. The dispatcher cannot derive them
// itself — it deliberately treats the params blob as opaque — but it needs them
// to publish an op's output to the rest of the chip, because L1/L2 are
// incoherent and the plain fsw.ps the kernels store with is not visible across
// shires. publish_mask says WHICH of those ranges actually need publishing: bit
// d is set only if some LATER instruction in the same segment reads dst[d].
// Ranges nobody in the segment consumes cost nothing — the launch-ending
// firmware cleanup flushes them, exactly as it does today.
struct ggml_et_uberkernel_inst {
    uint16_t                        kernel_id;
    uint16_t                        publish_mask;
    uint32_t                        params_offset;
    uint32_t                        params_size;
    uint32_t                        num_dst;
    struct ggml_et_uberkernel_range dst[GGML_ET_UBERKERNEL_MAX_DST];
};

// The single set of arguments the uberkernel launch itself carries: two
// device pointers (instruction array + params blob) and their geometry.
struct ggml_et_uberkernel_params {
    uint32_t num_insts;
    uint32_t inst_stride;
    uint64_t insts;
    uint64_t params_blob;
};
