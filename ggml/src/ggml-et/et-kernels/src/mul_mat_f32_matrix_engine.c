#include <etsoc/common/utils.h>
#include <stdint.h>
#include "ggml_tensor.h"
#include "platform.h"
#include "tensor.h"

/*
 * GGML MUL_MAT on ET-SoC-1 via the TensorFMA32 matrix engine.
 *
 * Computes a tiled 16x16x16 GEMM over an (m_tiles x n_tiles x batch) grid.
 * Even harts each process a strided subset of the tile grid (odd harts lack
 * tensor-engine access); the batch loop also handles src0/src1 broadcasting.
 *
 * Shape constraints (guaranteed by the backend's supports_op):
 *   - src0 is [M][K] row-major FP32, M a multiple of 16
 *   - src1 is [N][K] row-major FP32, K a multiple of 16
 *   - dst  is [N][M] row-major FP32 (GGML's transposed output)
 *   - N may have a ragged final tile (n_cur < 16), handled via the edge fields
 *   - GGML semantics: dst[n][m] = Σ_k src0[m][k] * src1[n][k]
 *   - all data pointers are 64-byte aligned
 *
 * FMA mapping (FMA computes C[i][j] = Σ_k A[i][k] * B[k][j]):
 *   A_fma[i][k] = src1[n+i][k]   -> plain TensorLoad          -> SCP 0-15
 *   B_fma[k][j] = src0[m+j][k]   -> TensorLoadTranspose32     -> SCP 16-31 / 32-47
 *     (Transpose32 loads 16 memory rows of src0, each 16 FP32,
 *      writing SCP[base+k].e[j] = src0[j][k]. B is double-buffered across the
 *      two SCP ranges so its load hides under the previous K-step's FMA.)
 *   C_fma[i][j] = dst[n+i][m+j]  -> stored from f-regs f0-f31 to memory
 *
 * SCP budget: 48 of 48 lines - A@0-15, B double-buffer@16-31 and 32-47.
 *   Fully consumed, which is why A cannot also be double-buffered.
 * f-register budget: all 32 (16 C rows x 2 regs each).
 */


#define L1D_NUM_SETS      16
#define L1D_NUM_WAYS      4
#define L1D_LINE_SIZE     64

#define TILE      16  // hardware tile size
#define NUM_HARTS 1024

// L1 scratchpad line map (48 lines total): A single-buffered, B double-buffered.
#define A_SCP   0          // A operand   -> SCP lines 0-15
#define B_SCP0  TILE       // B buffer 0  -> SCP lines 16-31
#define B_SCP1  (2 * TILE) // B buffer 1  -> SCP lines 32-47

// Field encodings for the tensor_load / tensor_fma / tensor_store CSRs.
#define TL_PLAIN        0  // tensor_load transformation: plain (non-transposed) load
#define TL_TRANSPOSE32  7  // tensor_load transformation: TensorLoadTranspose32
#define FMA_OP_F32      0  // tensor_fma opcode: TensorFMA32
#define FMA_BCOLS_16    3  // tensor_fma b_num_col=3 -> 16 columns  (4*BCOLS+4)
#define STORE_SIZE_64B  3  // tensor_store cols=3    -> 64B/row     (16*SIZE+16)

int entry_point(struct ggml_et_binary_params* params, void* env) {
    uint64_t hart_id = get_hart_id();

    // Odd harts lack tensor-engine access; only even harts run.
    if (hart_id & 1) {
        return 0;
    }

    uint64_t global_id = ((hart_id >> 6) << 5) + ((hart_id >> 1) & 0x1F);

    // ===== Dimensions =====
    const int64_t K = params->src0.ne[0];
    const int64_t M = params->src0.ne[1];
    const int64_t N = params->src1.ne[1];

    const int64_t ne2_0 = params->src0.ne[2];
    const int64_t ne3_0 = params->src0.ne[3];
    const int64_t ne2_1 = params->src1.ne[2];
    const int64_t ne3_1 = params->src1.ne[3];

    // ===== Byte strides =====
    const int64_t nb1_0 = params->src0.nb[1];
    const int64_t nb2_0 = params->src0.nb[2];
    const int64_t nb3_0 = params->src0.nb[3];

    const int64_t nb1_1 = params->src1.nb[1];
    const int64_t nb2_1 = params->src1.nb[2];
    const int64_t nb3_1 = params->src1.nb[3];

    const int64_t nb1_d = params->dst.nb[1];
    const int64_t nb2_d = params->dst.nb[2];
    const int64_t nb3_d = params->dst.nb[3];

    const char* src0_base = (const char*)params->src0.data;
    const char* src1_base = (const char*)params->src1.data;
    char*       dst_base  = (char*)params->dst.data;

    setup_cache_scp();
    CLEAR_TENSOR_ERROR;

    // ===== Tile grid =====
    const int64_t m_tiles = M / TILE;
    const int64_t n_tiles = (N + TILE - 1) / TILE;   // ceil for N edge
    const int64_t tiles_per_batch = m_tiles * n_tiles;
    const int64_t batch_count     = ne2_1 * ne3_1;
    const int64_t total_tiles     = batch_count * tiles_per_batch;

    const int64_t r2 = ne2_1 / ne2_0;
    const int64_t r3 = ne3_1 / ne3_0;

    for (int64_t tile = global_id; tile < total_tiles; tile += NUM_HARTS) {

        const int64_t batch_idx     = tile / tiles_per_batch;
        const int64_t tile_in_batch = tile % tiles_per_batch;
        const int64_t nb_idx = tile_in_batch / m_tiles;
        const int64_t mb_idx = tile_in_batch % m_tiles;

        const int64_t i3   = batch_idx / ne2_1;
        const int64_t i2   = batch_idx % ne2_1;
        const int64_t i2_0 = i2 / r2;
        const int64_t i3_0 = i3 / r3;

        const char* src0_batch = src0_base + i3_0 * nb3_0 + i2_0 * nb2_0;
        const char* src1_batch = src1_base + i3   * nb3_1 + i2   * nb2_1;
        char*       dst_batch  = dst_base  + i3   * nb3_d + i2   * nb2_d;

        // dst is [N][M] (GGML transposed): nb_idx/mb_idx index the N/M tiles,
        // n0/m0 are their element bases. Distinct from the nbX_Y byte strides.
        const int64_t n0 = nb_idx * TILE;
        const int64_t m0 = mb_idx * TILE;

        // N edge: last tile may have fewer than 16 rows
        const int64_t n_cur = (n0 + TILE <= N) ? TILE : (N - n0);

        // K accumulation, double-buffered. Prologue loads A(0) and B(0); the loop
        // then issues each B(kb+1) under the current FMA so the B load latency
        // hides behind the MAC. A stays single-buffered (SCP is full at 48 lines),
        // so its load is exposed after the FMA that reads it.
        tensor_load(
            /*use_tmask=*/false, /*use_coop=*/false,
            /*dst_start=*/A_SCP,
            /*transformation=*/TL_PLAIN,
            /*use_tenb=*/0,
            /*addr=*/(uint64_t)(src1_batch + n0 * nb1_1),
            /*offset=*/0,
            /*num_lines=*/n_cur - 1,        // N edge
            /*stride=*/(uint64_t)nb1_1,
            /*id=*/0
        );
        tensor_load(
            /*use_tmask=*/false, /*use_coop=*/false,
            /*dst_start=*/B_SCP0,
            /*transformation=*/TL_TRANSPOSE32,
            /*use_tenb=*/0,
            /*addr=*/(uint64_t)(src0_batch + m0 * nb1_0),
            /*offset=*/0,
            /*num_lines=*/TILE - 1,
            /*stride=*/(uint64_t)nb1_0,
            /*id=*/1
        );

        for (int64_t kb = 0; kb < K; kb += TILE) {
            // Software pipeline, one K-tile per iteration:
            //   (1) wait operands B(kb),A(kb)  (2) FMA into f-regs f0-f31
            //   (3) prefetch B(kb+1) into the other buffer under the FMA
            //   (4) wait FMA, then (5) refill single-buffered A(kb+1)
            const int64_t  dbuf    = (kb / TILE) & 1;          // B buffer this K-step reads
            const uint64_t b_read  = dbuf ? B_SCP1 : B_SCP0;   // FMA reads B(kb) here
            const uint64_t b_write = dbuf ? B_SCP0 : B_SCP1;   // prefetch B(kb+1) into the other

            tensor_wait(TENSOR_LOAD_WAIT_1);                   // B(kb) (issued under previous FMA)
            tensor_wait(TENSOR_LOAD_WAIT_0);                   // A(kb)

            tensor_fma(
                /*use_tmask=*/false,
                /*b_num_col=*/FMA_BCOLS_16,    // -> 16 M columns (M is always a full tile)
                /*a_num_rows=*/n_cur - 1,      // N edge
                /*a_num_cols=*/TILE - 1,       // K always full tile
                /*offset=*/0,
                /*tenc_loc=*/false, /*tenb_unsigned=*/false, /*tena_unsigned=*/false,
                /*tenb_loc=*/false,
                /*scp_loc_b=*/b_read,
                /*scp_loc_a=*/A_SCP,
                /*opcode=*/FMA_OP_F32,
                /*first_pass=*/(kb == 0)       // first pass overwrites TenC; else accumulate
            );
            // Constraint: tensor_fma writes results to f0-f31, clobbering the whole FP
            // register file. No live FP value may be carried across this call unless it is
            // spilled to the stack. The full 16x16 C tile fills f0-f31, which is why the
            // PRM prescribes latency-hiding rather than register-tiling for this GEMM.

            // Issue B(kb+1) into the OTHER B buffer while the FMA runs.
            if (kb + TILE < K) {
                tensor_load(
                    /*use_tmask=*/false, /*use_coop=*/false,
                    /*dst_start=*/b_write,
                    /*transformation=*/TL_TRANSPOSE32,
                    /*use_tenb=*/0,
                    /*addr=*/(uint64_t)(src0_batch + m0 * nb1_0 + (kb + TILE) * sizeof(float)),
                    /*offset=*/0,
                    /*num_lines=*/TILE - 1,
                    /*stride=*/(uint64_t)nb1_0,
                    /*id=*/1
                );
            }

            tensor_wait(TENSOR_FMA_WAIT);

            // A is single-buffered: its next load can only issue once the FMA that
            // reads it has completed, otherwise it would overwrite A(kb) mid-FMA (WAR).
            if (kb + TILE < K) {
                tensor_load(
                    /*use_tmask=*/false, /*use_coop=*/false,
                    /*dst_start=*/A_SCP,
                    /*transformation=*/TL_PLAIN,
                    /*use_tenb=*/0,
                    /*addr=*/(uint64_t)(src1_batch + n0 * nb1_1 + (kb + TILE) * sizeof(float)),
                    /*offset=*/0,
                    /*num_lines=*/n_cur - 1,
                    /*stride=*/(uint64_t)nb1_1,
                    /*id=*/0
                );
            }
        }

        // Store n_cur rows x 64 bytes
        tensor_store(
            /*reg_stride=*/0,
            /*start_reg=*/0,
            /*cols=*/STORE_SIZE_64B,           // -> 64B/row
            /*Arows=*/n_cur - 1,               // N edge
            /*addr=*/(uint64_t)(dst_batch + n0 * nb1_d + m0 * sizeof(float)),
            /*coop_store=*/0,
            /*stride=*/(uint64_t)nb1_d
        );

        tensor_wait(TENSOR_STORE_WAIT);
    }

    // tensor_store bypasses L1/L2 and ET-SoC1 stores are non-coherent across shires;
    // this barrier makes finished results visible before the kernel returns.
    FENCE;
    return 0;
}
