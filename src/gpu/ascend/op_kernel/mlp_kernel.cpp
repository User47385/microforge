#include "kernel_operator.h"

using namespace AscendC;

namespace {
__aicore__ inline float sigmoid_gate(float x)
{
    return x / (1.0f + AscendC::Exp(-x));
}

__aicore__ inline void mlp_forward(
    const GlobalTensor<float>& w,
    const GlobalTensor<int32_t>& in_d,
    const GlobalTensor<int32_t>& out_d,
    const GlobalTensor<int32_t>& w_off,
    const GlobalTensor<int32_t>& b_off,
    const GlobalTensor<int32_t>& act_off,
    int32_t feat,
    int32_t layers,
    const LocalTensor<float>& input,
    const LocalTensor<float>& acts)
{
    for (int32_t j = 0; j < feat; ++j) {
        acts.SetValue(j, input.GetValue(j));
    }
    for (int32_t l = 0; l < layers; ++l) {
        int32_t in = in_d.GetValue(l);
        int32_t out = out_d.GetValue(l);
        int32_t wo = w_off.GetValue(l);
        int32_t bo = b_off.GetValue(l);
        int32_t ai = act_off.GetValue(l);
        int32_t ao = act_off.GetValue(l + 1);
        for (int32_t i = 0; i < out; ++i) {
            float z = w.GetValue(bo + i);
            int32_t base = wo + i * in;
            for (int32_t j = 0; j < in; ++j) {
                z += w.GetValue(base + j) * acts.GetValue(ai + j);
            }
            acts.SetValue(ao + i, (l == layers - 1) ? z : Tanh(z));
        }
    }
}
}

extern "C" __global__ __aicore__ void mlp_shard(
    GM_ADDR weights, GM_ADDR samples, GM_ADDR meta,
    GM_ADDR in_dims, GM_ADDR out_dims, GM_ADDR w_offs,
    GM_ADDR b_offs, GM_ADDR act_offs, GM_ADDR scalars,
    GM_ADDR grads, GM_ADDR loss)
{
    GlobalTensor<float> w;
    w.SetGlobalBuffer((__gm__ float*)weights);
    GlobalTensor<float> samp;
    samp.SetGlobalBuffer((__gm__ float*)samples);
    GlobalTensor<int32_t> meta_t;
    meta_t.SetGlobalBuffer((__gm__ int32_t*)meta);
    GlobalTensor<int32_t> in_t;
    in_t.SetGlobalBuffer((__gm__ int32_t*)in_dims);
    GlobalTensor<int32_t> out_t;
    out_t.SetGlobalBuffer((__gm__ int32_t*)out_dims);
    GlobalTensor<int32_t> wo_t;
    wo_t.SetGlobalBuffer((__gm__ int32_t*)w_offs);
    GlobalTensor<int32_t> bo_t;
    bo_t.SetGlobalBuffer((__gm__ int32_t*)b_offs);
    GlobalTensor<int32_t> ao_t;
    ao_t.SetGlobalBuffer((__gm__ int32_t*)act_offs);
    GlobalTensor<int32_t> sc_t;
    sc_t.SetGlobalBuffer((__gm__ int32_t*)scalars);
    GlobalTensor<float> g;
    g.SetGlobalBuffer((__gm__ float*)grads);
    GlobalTensor<float> l;
    l.SetGlobalBuffer((__gm__ float*)loss);

    int32_t feat = meta_t.GetValue(0);
    int32_t tgt = meta_t.GetValue(1);
    int32_t layers = meta_t.GetValue(2);
    int32_t total_units = meta_t.GetValue(3);
    int32_t max_dim = meta_t.GetValue(4);
    int32_t count = sc_t.GetValue(0);
    int32_t stride = feat + tgt;

    TPipe pipe;
    TBuf<TPosition::VECCALC> acts_buf;
    TBuf<TPosition::VECCALC> in_buf;
    TBuf<TPosition::VECCALC> da_buf;
    TBuf<TPosition::VECCALC> db_buf;
    pipe.InitBuffer(acts_buf, total_units * (int32_t)sizeof(float));
    pipe.InitBuffer(in_buf, feat * (int32_t)sizeof(float));
    pipe.InitBuffer(da_buf, max_dim * (int32_t)sizeof(float));
    pipe.InitBuffer(db_buf, max_dim * (int32_t)sizeof(float));
    LocalTensor<float> acts = acts_buf.Get<float>();
    LocalTensor<float> input = in_buf.Get<float>();
    LocalTensor<float> da = da_buf.Get<float>();
    LocalTensor<float> db = db_buf.Get<float>();

    float loss_sum = 0.0f;
    int32_t pid = GetBlockIdx();
    int32_t pnum = GetBlockNum();
    for (int32_t n = pid; n < count; n += pnum) {
        int32_t base = n * stride;
        for (int32_t j = 0; j < feat; ++j) {
            input.SetValue(j, samp.GetValue(base + j));
        }
        mlp_forward(w, in_t, out_t, wo_t, bo_t, ao_t, feat, layers, input, acts);
        int32_t out_off = ao_t.GetValue(layers);
        float inv = 1.0f / (float)tgt;
        float per = 0.0f;
        for (int32_t i = 0; i < tgt; ++i) {
            float d = acts.GetValue(out_off + i) - samp.GetValue(base + feat + i);
            per += d * d * inv;
            da.SetValue(i, 2.0f * d * inv);
        }
        loss_sum += per;
        int32_t cur = tgt;
        for (int32_t l = layers - 1; l >= 0; --l) {
            int32_t in = in_t.GetValue(l);
            int32_t out = out_t.GetValue(l);
            int32_t wo = wo_t.GetValue(l);
            int32_t bo = bo_t.GetValue(l);
            int32_t ai = ao_t.GetValue(l);
            for (int32_t i = 0; i < out; ++i) {
                float d = da.GetValue(i);
                int32_t wb = wo + i * in;
                for (int32_t j = 0; j < in; ++j) {
                    int32_t gi = wb + j;
                    g.SetValue(gi, g.GetValue(gi) + d * acts.GetValue(ai + j));
                }
                g.SetValue(bo + i, g.GetValue(bo + i) + d);
            }
            if (l == 0) {
                break;
            }
            for (int32_t j = 0; j < in; ++j) {
                float s = 0.0f;
                for (int32_t i = 0; i < cur; ++i) {
                    s += w.GetValue(wo + i * in + j) * da.GetValue(i);
                }
                float a = acts.GetValue(ai + j);
                db.SetValue(j, s * (1.0f - a * a));
            }
            for (int32_t j = 0; j < cur; ++j) {
                da.SetValue(j, db.GetValue(j));
            }
            cur = in;
        }
    }
    if (pid == 0) {
        l.SetValue(0, loss_sum);
    }
}

extern "C" __global__ __aicore__ void mlp_predict(
    GM_ADDR weights, GM_ADDR samples, GM_ADDR meta,
    GM_ADDR in_dims, GM_ADDR out_dims, GM_ADDR w_offs,
    GM_ADDR b_offs, GM_ADDR act_offs, GM_ADDR scalars,
    GM_ADDR preds)
{
    GlobalTensor<float> w;
    w.SetGlobalBuffer((__gm__ float*)weights);
    GlobalTensor<float> samp;
    samp.SetGlobalBuffer((__gm__ float*)samples);
    GlobalTensor<int32_t> meta_t;
    meta_t.SetGlobalBuffer((__gm__ int32_t*)meta);
    GlobalTensor<int32_t> in_t;
    in_t.SetGlobalBuffer((__gm__ int32_t*)in_dims);
    GlobalTensor<int32_t> out_t;
    out_t.SetGlobalBuffer((__gm__ int32_t*)out_dims);
    GlobalTensor<int32_t> wo_t;
    wo_t.SetGlobalBuffer((__gm__ int32_t*)w_offs);
    GlobalTensor<int32_t> bo_t;
    bo_t.SetGlobalBuffer((__gm__ int32_t*)b_offs);
    GlobalTensor<int32_t> ao_t;
    ao_t.SetGlobalBuffer((__gm__ int32_t*)act_offs);
    GlobalTensor<int32_t> sc_t;
    sc_t.SetGlobalBuffer((__gm__ int32_t*)scalars);
    GlobalTensor<float> p;
    p.SetGlobalBuffer((__gm__ float*)preds);

    int32_t feat = meta_t.GetValue(0);
    int32_t tgt = meta_t.GetValue(1);
    int32_t layers = meta_t.GetValue(2);
    int32_t total_units = meta_t.GetValue(3);
    int32_t count = sc_t.GetValue(0);

    TPipe pipe;
    TBuf<TPosition::VECCALC> acts_buf;
    TBuf<TPosition::VECCALC> in_buf;
    pipe.InitBuffer(acts_buf, total_units * (int32_t)sizeof(float));
    pipe.InitBuffer(in_buf, feat * (int32_t)sizeof(float));
    LocalTensor<float> acts = acts_buf.Get<float>();
    LocalTensor<float> input = in_buf.Get<float>();

    int32_t pid = GetBlockIdx();
    int32_t pnum = GetBlockNum();
    for (int32_t n = pid; n < count; n += pnum) {
        int32_t base = n * feat;
        for (int32_t j = 0; j < feat; ++j) {
            input.SetValue(j, samp.GetValue(base + j));
        }
        mlp_forward(w, in_t, out_t, wo_t, bo_t, ao_t, feat, layers, input, acts);
        int32_t out_off = ao_t.GetValue(layers);
        for (int32_t i = 0; i < tgt; ++i) {
            p.SetValue(n * tgt + i, acts.GetValue(out_off + i));
        }
    }
}
