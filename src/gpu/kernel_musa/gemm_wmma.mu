// Self-developed MUSA WMMA BF16 GEMM prototype for MTT S4000 (mp_22).
//
// C[M,N] = A[M,K] * B[N,K]^T
//   A: row-major BF16 M x K
//   B: row-major BF16 N x K
//   C: row-major F32   M x N
//
// Block tile: BM=128, BN=256, BK=32, 512 threads (16 warps).
// Warp tile:  32 x 64  (2 x 4 WMMA 16x16x16 accumulators), 8 accumulators/warp.
// A/B tiles are staged in shared memory so each K tile is reused by all warps.
//
// This file is intentionally standalone: compile it with the MUSA compiler and
// link against the MUSA runtime.  It is not yet wired into the Rust resident
// engine because the S4000 instance was unavailable when it was written.
//
// Build (on a MUSA host, adjust mcc path if needed):
//   /usr/local/musa/bin/mcc -O3 -arch=mp_22 -I/usr/local/musa/include \
//       src/gpu/kernel_musa/gemm_wmma.mu -o /tmp/gemm_wmma
// Run:
//   LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/lib/x86_64-linux-gnu /tmp/gemm_wmma
//
// Expected: correctness check on 128x256x64, then a benchmark on
// 2048x5632x2048 (same shape as the muBLAS 57.2T result).

#include <musa_runtime.h>
#include <musa_fp16.h>
#include <mma.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

using namespace mtmusa;

static constexpr int BM = 128;
static constexpr int BN = 256;
static constexpr int BK = 32;

extern "C" __global__ void gemm_bf16_wmma(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ __align__(128) __mt_bfloat16 sA[BM * BK];
    __shared__ __align__(128) __mt_bfloat16 sB[BN * BK];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 2;       // 0..3  -> 32 rows each
    const int wn = warp & 3;        // 0..3  -> 64 cols each
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
    for (int mi = 0; mi < 2; ++mi)
        for (int ni = 0; ni < 4; ++ni)
            wmma::fill_fragment(acc[mi][ni], 0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Stage A tile [BM, BK] (row-major) and B tile [BN, BK] (row-major).
        for (int idx = tid; idx < BM * BK; idx += blockDim.x) {
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = m0 + r;
            const int gc = k0 + c;
            sA[idx] = (gr < M && gc < K)
                        ? A[(size_t)gr * K + gc]
                        : __float2bfloat16(0.0f);
        }
        for (int idx = tid; idx < BN * BK; idx += blockDim.x) {
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = n0 + r;
            const int gc = k0 + c;
            sB[idx] = (gr < N && gc < K)
                        ? B[(size_t)gr * K + gc]
                        : __float2bfloat16(0.0f);
        }
        __syncthreads();

        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __mt_bfloat16, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __mt_bfloat16, wmma::col_major> b[4];
            for (int mi = 0; mi < 2; ++mi) {
                const __mt_bfloat16* pa = sA + (wm * 32 + mi * 16) * BK + kk;
                wmma::load_matrix_sync(a[mi], pa, BK);
            }
            for (int ni = 0; ni < 4; ++ni) {
                const __mt_bfloat16* pb = sB + (wn * 64 + ni * 16) * BK + kk;
                wmma::load_matrix_sync(b[ni], pb, BK);
            }
            for (int mi = 0; mi < 2; ++mi)
                for (int ni = 0; ni < 4; ++ni)
                    wmma::mma_sync(acc[mi][ni], a[mi], b[ni], acc[mi][ni], false);
        }
        __syncthreads();
    }

    for (int mi = 0; mi < 2; ++mi) {
        for (int ni = 0; ni < 4; ++ni) {
            const int row = m0 + wm * 32 + mi * 16;
            const int col = n0 + wn * 64 + ni * 16;
            if (row + 16 <= M && col + 16 <= N) {
                wmma::store_matrix_sync(C + (size_t)row * N + col,
                                        acc[mi][ni], N, wmma::mem_row_major);
            }
        }
    }
}

static unsigned short f32_to_bf16(float f) {
    unsigned int x;
    std::memcpy(&x, &f, sizeof(x));
    // round-to-nearest-even on the top 16 bits
    const unsigned int lsb = (x >> 16) & 1u;
    x += 0x7fffu + lsb;
    return (unsigned short)(x >> 16);
}

static float bf16_to_f32(unsigned short h) {
    unsigned int x = (unsigned int)h << 16;
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int run_case(int M, int N, int K, bool check) {
    const size_t an = (size_t)M * K;
    const size_t bn = (size_t)N * K;
    const size_t cn = (size_t)M * N;
    std::vector<unsigned short> hA(an), hB(bn);
    std::vector<float> hC(cn, 0.0f);
    for (size_t i = 0; i < an; ++i) hA[i] = f32_to_bf16(((int)(i % 17) - 8) * 0.0625f);
    for (size_t i = 0; i < bn; ++i) hB[i] = f32_to_bf16(((int)(i % 13) - 6) * 0.0625f);

    void *dA = nullptr, *dB = nullptr, *dC = nullptr;
    if (musaMalloc(&dA, an * 2) != musaSuccess ||
        musaMalloc(&dB, bn * 2) != musaSuccess ||
        musaMalloc(&dC, cn * 4) != musaSuccess) {
        std::printf("musaMalloc failed\n");
        return 1;
    }
    musaMemcpy(dA, hA.data(), an * 2, musaMemcpyHostToDevice);
    musaMemcpy(dB, hB.data(), bn * 2, musaMemcpyHostToDevice);
    musaMemset(dC, 0, cn * 4);

    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dim3 block(512);
    gemm_bf16_wmma<<<grid, block>>>((const __mt_bfloat16*)dA, (const __mt_bfloat16*)dB,
                                    (float*)dC, M, N, K);
    if (musaDeviceSynchronize() != musaSuccess) {
        std::printf("kernel failed for %dx%dx%d\n", M, N, K);
        return 1;
    }

    if (check) {
        musaMemcpy(hC.data(), dC, cn * 4, musaMemcpyDeviceToHost);
        double max_err = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k)
                    ref += (double)bf16_to_f32(hA[(size_t)m * K + k]) *
                           (double)bf16_to_f32(hB[(size_t)n * K + k]);
                double err = std::fabs(ref - (double)hC[(size_t)m * N + n]);
                if (err > max_err) max_err = err;
            }
        }
        std::printf("check %dx%dx%d: max_abs_err=%.6g\n", M, N, K, max_err);
    }

    // Benchmark: 3 warmups + 10 timed launches.
    for (int i = 0; i < 3; ++i)
        gemm_bf16_wmma<<<grid, block>>>((const __mt_bfloat16*)dA, (const __mt_bfloat16*)dB,
                                        (float*)dC, M, N, K);
    musaDeviceSynchronize();
    const int iters = 10;
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i)
        gemm_bf16_wmma<<<grid, block>>>((const __mt_bfloat16*)dA, (const __mt_bfloat16*)dB,
                                        (float*)dC, M, N, K);
    musaDeviceSynchronize();
    double dt = (now_ms() - t0) / iters;
    double flops = 2.0 * M * N * K;
    std::printf("bench %dx%dx%d: %.3f ms  %.2f TFLOPS\n", M, N, K, dt, flops / (dt * 1e9));

    musaFree(dA); musaFree(dB); musaFree(dC);
    return 0;
}

int main() {
    if (musaSetDevice(0) != musaSuccess) {
        std::printf("musaSetDevice failed\n");
        return 1;
    }
    if (run_case(128, 256, 64, true)) return 1;
    run_case(2048, 5632, 2048, false);
    return 0;
}
