#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>

#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__

struct Dim3 { int x = 0, y = 0, z = 0; };
static Dim3 blockIdx{0,0,0}, blockDim{1,1,1}, threadIdx{0,0,0};
static void atomicAdd(float* p, float v) { *p += v; }

#include "../src/cuda/mlp.cu"

struct Layout {
    std::vector<int> in, out, wo, bo, ao;
    int total_units = 0, max_dim = 0, param_count = 0;
};

Layout layout(const std::vector<int>& sizes) {
    Layout L;
    L.ao.push_back(0);
    int acc = 0;
    for (int s : sizes) { acc += s; L.ao.push_back(acc); }
    L.total_units = acc;
    L.max_dim = *std::max_element(sizes.begin(), sizes.end());
    for (size_t i = 0; i + 1 < sizes.size(); ++i) {
        int in = sizes[i], out = sizes[i+1];
        L.in.push_back(in); L.out.push_back(out);
        L.wo.push_back(L.param_count);
        L.param_count += in * out;
        L.bo.push_back(L.param_count);
        L.param_count += out;
    }
    return L;
}

struct Result { double loss; std::vector<float> grads; };

Result run(const Layout& L, std::vector<float> w, const std::vector<float>& samples,
           int count, int feat, int target) {
    std::vector<float> grads(L.param_count, 0.0f);
    std::vector<double> losses(count, 0.0);
    std::vector<float> acts(count * L.total_units, 0.0f);
    std::vector<float> da(count * L.max_dim, 0.0f);
    std::vector<float> db(count * L.max_dim, 0.0f);
    blockDim.x = 1; blockIdx.x = 0;
    for (int i = 0; i < count; ++i) {
        threadIdx.x = i;
        mlp_shard(w.data(), samples.data(), grads.data(), losses.data(),
                  acts.data(), da.data(), db.data(),
                  count, feat, target, (int)L.in.size(),
                  L.in.data(), L.out.data(), L.wo.data(), L.bo.data(), L.ao.data(),
                  L.total_units, L.max_dim);
    }
    double loss = 0.0;
    for (double v : losses) loss += v;
    return {loss, grads};
}

bool check_arch(const std::vector<int>& sizes, int count, int feat, int target) {
    Layout L = layout(sizes);
    std::vector<float> w(L.param_count);
    for (int i = 0; i < L.param_count; ++i) w[i] = std::sin(i * 0.37f) * 0.8f + 0.05f;

    std::vector<float> samples(count * (feat + target));
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < feat; ++j) {
            samples[i * (feat + target) + j] = std::sin((i + 1) * (j + 2) * 0.41f);
        }
        for (int j = 0; j < target; ++j) {
            samples[i * (feat + target) + feat + j] = std::cos((i + 2) * (j + 3) * 0.29f);
        }
    }

    Result r = run(L, w, samples, count, feat, target);
    double max_err = 0.0;
    for (int i = 0; i < L.param_count; ++i) {
        float orig = w[i];
        float eps = 1e-3f;
        w[i] = orig + eps;
        double lp = run(L, w, samples, count, feat, target).loss;
        w[i] = orig - eps;
        double lm = run(L, w, samples, count, feat, target).loss;
        w[i] = orig;
        double numeric = (lp - lm) / (2.0 * eps);
        double analytic = r.grads[i];
        double err = std::fabs(numeric - analytic);
        max_err = std::max(max_err, err);
        if (err > 2e-2 * (1.0 + std::fabs(numeric))) {
            printf("MISMATCH arch first=%d param %d analytic=%.6f numeric=%.6f\n",
                   sizes[0], i, analytic, numeric);
            return false;
        }
    }
    printf("arch [");
    for (size_t i = 0; i < sizes.size(); ++i) printf("%s%d", i ? "," : "", sizes[i]);
    printf("] params=%d loss=%.6f max_abs_error=%.6g\n", L.param_count, r.loss, max_err);
    return true;
}

int main() {
    bool ok = true;
    ok &= check_arch({2, 3, 2}, 2, 2, 2);
    ok &= check_arch({2, 4, 3, 2}, 3, 2, 2);
    ok &= check_arch({3, 5, 4, 2}, 3, 3, 2);
    if (!ok) return 1;
    printf("KERNEL_GRADCHECK_OK\n");
    return 0;
}
