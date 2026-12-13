// Post-processing kernels: accumulation resolve and tone mapping.
#include "kernels.h"
#include "vec.h"

namespace ptk {

__global__ void k_resolve(const float4* __restrict__ accum, float4* __restrict__ out, int n, float inv) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 a = accum[i];
  out[i] = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}

__global__ void k_resolve_normal(const float4* __restrict__ accum, float4* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float3 v = make3(accum[i]);
  float l = length(v);
  v = l > 0.0f ? v / l : f3(0.0f);
  out[i] = make_float4(v.x, v.y, v.z, 0.0f);
}

__device__ __forceinline__ float srgb_oetf(float x) {
  x = saturate(x);
  return x <= 0.0031308f ? 12.92f * x : 1.055f * __powf(x, 1.0f / 2.4f) - 0.055f;
}

__device__ float3 aces_fitted(float3 v) {
  float3 a = make_float3(0.59719f * v.x + 0.35458f * v.y + 0.04823f * v.z,
                         0.07600f * v.x + 0.90834f * v.y + 0.01566f * v.z,
                         0.02840f * v.x + 0.13383f * v.y + 0.83777f * v.z);
  float3 b = (a * (a + f3(0.0245786f)) - f3(0.000090537f)) / (a * (a * 0.983729f + f3(0.4329510f)) + f3(0.238081f));
  return make_float3(1.60475f * b.x - 0.53108f * b.y - 0.07367f * b.z,
                     -0.10208f * b.x + 1.10813f * b.y - 0.00605f * b.z,
                     -0.00327f * b.x - 0.07276f * b.y + 1.07602f * b.z);
}

__device__ float agx_contrast(float x) {
  float x2 = x * x, x4 = x2 * x2;
  return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
}

// Minimal AgX (Benjamin Wrensch's fit of Troy Sobotka's AgX). Output is display encoded.
__device__ float3 agx(float3 v) {
  float3 a = make_float3(0.842479062253094f * v.x + 0.0784335999999992f * v.y + 0.0792237451477643f * v.z,
                         0.0423282422610123f * v.x + 0.878468636469772f * v.y + 0.0791661274605434f * v.z,
                         0.0423756549057051f * v.x + 0.0784336f * v.y + 0.879142973793104f * v.z);
  const float min_ev = -12.47393f, max_ev = 4.026069f;
  a = make_float3(clampf(log2f(fmaxf(a.x, 1e-10f)), min_ev, max_ev), clampf(log2f(fmaxf(a.y, 1e-10f)), min_ev, max_ev),
                  clampf(log2f(fmaxf(a.z, 1e-10f)), min_ev, max_ev));
  a = (a - f3(min_ev)) / (max_ev - min_ev);
  a = make_float3(agx_contrast(a.x), agx_contrast(a.y), agx_contrast(a.z));
  return make_float3(1.19687900512017f * a.x - 0.0980208811401368f * a.y - 0.0990297440797205f * a.z,
                     -0.0528968517574562f * a.x + 1.15190312990417f * a.y - 0.0989611768448433f * a.z,
                     -0.0529716355144438f * a.x - 0.0980434501171241f * a.y + 1.15107367264116f * a.z);
}

__global__ void k_tonemap(const float4* __restrict__ hdr, uchar4* __restrict__ ldr, int n, float exposure, int op,
                          int srgb) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 h = hdr[i];
  float3 c = fmaxf3(make3(h), 0.0f) * exposure;
  bool encoded = false;
  switch (op) {
    case 1: c = c / (c + f3(1.0f)); break;
    case 2: c = aces_fitted(c); break;
    case 3: c = agx(c); encoded = true; break;
    default: break;
  }
  if (srgb && !encoded) c = make_float3(srgb_oetf(c.x), srgb_oetf(c.y), srgb_oetf(c.z));
  else if (!srgb && encoded) c = make_float3(__powf(saturate(c.x), 2.2f), __powf(saturate(c.y), 2.2f), __powf(saturate(c.z), 2.2f));
  ldr[i] = make_uchar4((unsigned char)(saturate(c.x) * 255.0f + 0.5f), (unsigned char)(saturate(c.y) * 255.0f + 0.5f),
                       (unsigned char)(saturate(c.z) * 255.0f + 0.5f), (unsigned char)(saturate(h.w) * 255.0f + 0.5f));
}

static inline int blocks(int n) { return (n + 255) / 256; }

void resolve(const float4* accum, float4* out, int n, float inv, cudaStream_t s) {
  k_resolve<<<blocks(n), 256, 0, s>>>(accum, out, n, inv);
}
void resolve_normal(const float4* accum, float4* out, int n, cudaStream_t s) {
  k_resolve_normal<<<blocks(n), 256, 0, s>>>(accum, out, n);
}
void tonemap(const float4* hdr, uchar4* ldr, int n, float exposure, int op, int srgb, cudaStream_t s) {
  k_tonemap<<<blocks(n), 256, 0, s>>>(hdr, ldr, n, exposure, op, srgb);
}

}  // namespace ptk
