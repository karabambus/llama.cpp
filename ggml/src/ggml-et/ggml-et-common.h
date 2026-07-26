#pragma once

#include <runtime/IRuntime.h>
#include <runtime/IProfiler.h>
#include <device-layer/IDeviceLayer.h>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>
#include "ggml-backend-impl.h"
#include "ggml-et-uberkernel-common.h"

std::shared_ptr<rt::IRuntime> ggml_et_runtime();

struct ggml_backend_et_buffer_type_context {
    int devidx;
    std::string name;
};

struct ggml_backend_et_buffer_context {
    int devidx;
    void * data;                    // Device memory pointer
    size_t size;
    rt::DeviceId rtid;
};

struct ggml_backend_et_context {
    int devidx;
};

// One slot of the uberkernel ring. The host vectors are the source of the H2D
// copy and so must stay untouched until that copy has drained; the device
// buffers are what the launched kernel reads. pending_event tells us when both
// are finished, which is the only point at which the slot may be reused.
struct ggml_backend_et_uberkernel_slot {
    std::vector<ggml_et_uberkernel_inst> insts;
    std::vector<std::byte>               params_blob;

    std::byte * device_insts           = nullptr;
    std::byte * device_params          = nullptr;
    size_t      device_insts_capacity  = 0;
    size_t      device_params_capacity = 0;

    rt::EventId pending_event{};
    bool        has_pending = false;
};

struct ggml_backend_et_uberkernel_context {
    bool     failed     = false;
    uint64_t shire_mask = 0;

    // Ops accumulate into slots[current_slot]. Committing a segment fires the
    // H2D + launch and rotates to the next slot, so the host can keep building
    // the next segment while the previous one is still in flight.
    static constexpr size_t         SLOT_COUNT = 4;
    ggml_backend_et_uberkernel_slot slots[SLOT_COUNT];
    size_t                          current_slot = 0;
};

struct ggml_backend_et_device_context {
    int devidx;
    rt::DeviceId rtid;
    std::string name;
    std::string desc;
    size_t total_mem;
    ggml_backend_buffer_type_t buftype;

    // Kernel management - default stream for ordered execution on this device
    rt::StreamId default_stream;
    std::unordered_map<std::string, rt::KernelId> loaded_kernels;

    // trace buffer - for printing support
    std::byte* trace_buffer;

    // Fuse a graph's ops into single launches. Opt-out via GGML_ET_UBERKERNEL=0.
    bool                               uberkernel_enabled = true;
    ggml_backend_et_uberkernel_context uberkernel;
};

struct ggml_backend_et_reg_ctx {
    std::vector<ggml_backend_dev_t> devices;
};
