// Self-developed MUSA WMMA BF16 GEMM prototype for MTT S4000 (mp_22).
//
// C[M,N] = A[M,K] * B[N,K]^T
//   A: row-major BF16 M x K
//   B: row-major BF16 N x K
//   C: row-major F32   M x N
//
// Current baseline: one warp per 16x16x16 output tile, one warp per block
// (block=32, grid=tiles_m*tiles_n).  On the S4000 SDK this is the only WMMA
// block mapping that produced all tiles correctly; a 256-thread block only
// wrote warp-0 tiles.  The WMMA path loads directly from global memory and is
// therefore memory-bound (~5.8 TFLOPS), far below muBLAS (57 TFLOPS).
// High-performance self-developed GEMM must use SQMMA/TME or mutlass.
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
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int tiles_n = (N + 15) / 16;
    const int tm = warp / tiles_n;
    const int tn = warp - tm * tiles_n;
    if (tm * 16 >= M || tn * 16 >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __mt_bfloat16, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __mt_bfloat16, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    for (int k0 = 0; k0 < K; k0 += 16) {
        const __mt_bfloat16* pa = A + (size_t)(tm * 16) * K + k0;
        const __mt_bfloat16* pb = B + (size_t)(tn * 16) * K + k0;
        wmma::load_matrix_sync(a, pa, K);
        wmma::load_matrix_sync(b, pb, K);
        wmma::mma_sync(c, a, b, c, false);
    }
    wmma::store_matrix_sync(C + (size_t)(tm * 16) * N + tn * 16, c, N, wmma::mem_row_major);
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

    const int tiles_n = (N + 15) / 16;
    const int tiles_m = (M + 15) / 16;
    const int total_warps = tiles_m * tiles_n;
    dim3 grid(total_warps);
    dim3 block(32);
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
