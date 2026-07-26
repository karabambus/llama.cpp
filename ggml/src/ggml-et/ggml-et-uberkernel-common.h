#pragma once

// Layout shared between the host (ggml-et-kernels.cpp, which builds the
// instruction stream) and the device dispatcher (et-kernels/src/uberkernel.c,
// which walks it). Any change here must be made on both sides at once.

#include <stdint.h>

// One fused op. params_offset indexes into the params blob that is uploaded
// alongside the instruction array; the bytes there are exactly the parameter
// struct the standalone kernel launch would have received.
struct ggml_et_uberkernel_inst {
    uint16_t kernel_id;
    uint16_t flags;
    uint32_t params_offset;
    uint32_t params_size;
};

// The single set of arguments the uberkernel launch itself carries: two
// device pointers (instruction array + params blob) and their geometry.
struct ggml_et_uberkernel_params {
    uint32_t num_insts;
    uint32_t inst_stride;
    uint64_t insts;
    uint64_t params_blob;
};
