// CUDA kernels for microforge's flat MLP.
//
// This file is compiled ahead of time to PTX (one variant per compute
// capability) and the PTX is embedded in the Rust binary.  At runtime only the
// NVIDIA driver (libcuda) is needed; nvcc/NVRTC is not required on the target.
//
// Layouts must match src/mlp.rs:
//   params: for each layer, out*in weights (row-major) followed by out biases.
//   acts:   [input | layer0 output | layer1 output | ...] flattened per sample.
//   grads:  same layout as params, accumulated with atomicAdd.
//   samples: count rows of (feat_dim features ++ target_dim targets).
//   preds:  count rows of target_dim outputs.
//
// One thread handles one sample.  This is deliberately simple and exact; the
// host can split a shard across one GPU and the cluster across GPUs/nodes.

__device__ __forceinline__ void mlp_forward(
    const float* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ acts,
    int feat_dim,
    int layer_count,
    const int* __restrict__ in_dims,
    const int* __restrict__ out_dims,
    const int* __restrict__ w_offs,
    const int* __restrict__ b_offs,
    const int* __restrict__ act_offs)
{
    for (int i = 0; i < feat_dim; ++i) {
        acts[i] = x[i];
    }
    for (int l = 0; l < layer_count; ++l) {
        const int in = in_dims[l];
        const int out = out_dims[l];
        const int wo = w_offs[l];
        const int bo = b_offs[l];
        const int ai = act_offs[l];
        const int ao = act_offs[l + 1];
        for (int i = 0; i < out; ++i) {
            float z = weights[bo + i];
            const float* row = weights + wo + i * in;
            for (int j = 0; j < in; ++j) {
                z += row[j] * acts[ai + j];
            }
            acts[ao + i] = (l == layer_count - 1) ? z : tanhf(z);
        }
    }
}

extern "C" __global__ void mlp_shard(
    const float* __restrict__ weights,
    const float* __restrict__ samples,
    float* __restrict__ grads,
    double* __restrict__ losses,
    float* __restrict__ acts_all,
    float* __restrict__ delta_a_all,
    float* __restrict__ delta_b_all,
    int count,
    int feat_dim,
    int target_dim,
    int layer_count,
    const int* __restrict__ in_dims,
    const int* __restrict__ out_dims,
    const int* __restrict__ w_offs,
    const int* __restrict__ b_offs,
    const int* __restrict__ act_offs,
    int total_units,
    int max_dim)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const int stride = feat_dim + target_dim;
    const float* x = samples + (long long)idx * stride;
    const float* y = x + feat_dim;
    float* acts = acts_all + (long long)idx * total_units;
    float* da = delta_a_all + (long long)idx * max_dim;
    float* db = delta_b_all + (long long)idx * max_dim;

    mlp_forward(weights, x, acts, feat_dim, layer_count,
                in_dims, out_dims, w_offs, b_offs, act_offs);

    const int out_off = act_offs[layer_count];
    const float inv_m = 1.0f / (float)target_dim;
    float loss = 0.0f;
    for (int i = 0; i < target_dim; ++i) {
        const float d = acts[out_off + i] - y[i];
        loss += d * d * inv_m;
        da[i] = 2.0f * d * inv_m;
    }
    losses[idx] = (double)loss;

    int cur = target_dim;
    for (int l = layer_count - 1; l >= 0; --l) {
        const int in = in_dims[l];
        const int out = out_dims[l];
        const int wo = w_offs[l];
        const int bo = b_offs[l];
        const int ai = act_offs[l];

        for (int i = 0; i < out; ++i) {
            const float d = da[i];
            if (d == 0.0f) {
                continue;
            }
            const int base = wo + i * in;
            for (int j = 0; j < in; ++j) {
                atomicAdd(&grads[base + j], d * acts[ai + j]);
            }
            atomicAdd(&grads[bo + i], d);
        }
        if (l == 0) {
            break;
        }
        for (int j = 0; j < in; ++j) {
            float s = 0.0f;
            for (int i = 0; i < cur; ++i) {
                s += weights[wo + i * in + j] * da[i];
            }
            const float a = acts[ai + j];
            db[j] = s * (1.0f - a * a);
        }
        float* tmp = da;
        da = db;
        db = tmp;
        cur = in;
    }
}

extern "C" __global__ void mlp_predict(
    const float* __restrict__ weights,
    const float* __restrict__ features,
    float* __restrict__ preds,
    float* __restrict__ acts_all,
    int count,
    int feat_dim,
    int target_dim,
    int layer_count,
    const int* __restrict__ in_dims,
    const int* __restrict__ out_dims,
    const int* __restrict__ w_offs,
    const int* __restrict__ b_offs,
    const int* __restrict__ act_offs,
    int total_units)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const float* x = features + (long long)idx * feat_dim;
    float* acts = acts_all + (long long)idx * total_units;
    mlp_forward(weights, x, acts, feat_dim, layer_count,
                in_dims, out_dims, w_offs, b_offs, act_offs);
    const int out_off = act_offs[layer_count];
    float* out = preds + (long long)idx * target_dim;
    for (int i = 0; i < target_dim; ++i) {
        out[i] = acts[out_off + i];
    }
}
