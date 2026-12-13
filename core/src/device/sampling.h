// Device sampling utilities: Owen-scrambled Sobol sampler, warps, ray offsetting.
#pragma once
#include "../vec.h"

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
  // lowbias32 (Chris Wellons)
  x ^= x >> 16; x *= 0x7feb352dU;
  x ^= x >> 15; x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

__device__ __forceinline__ uint32_t hash_combine(uint32_t seed, uint32_t v) {
  return seed ^ (v + 0x9e3779b9u + (seed << 6) + (seed >> 2));
}

// Burley 2020, "Practical Hash-based Owen Scrambling".
__device__ __forceinline__ uint32_t lk_permutation(uint32_t x, uint32_t seed) {
  x ^= x * 0x3d20adeau;
  x += seed;
  x *= (seed >> 16) | 1u;
  x ^= x * 0x05526c56u;
  x ^= x * 0x53a22864u;
  return x;
}
__device__ __forceinline__ uint32_t nested_uniform_scramble(uint32_t x, uint32_t seed) {
  x = __brev(x);
  x = lk_permutation(x, seed);
  return __brev(x);
}
__device__ __forceinline__ uint32_t sobol_dim1(uint32_t index) {
  uint32_t r = 0, v = 1u << 31;
  for (; index; index >>= 1, v ^= v >> 1)
    if (index & 1u) r ^= v;
  return r;
}
__device__ __forceinline__ float u32_to_unit(uint32_t x) { return (x >> 8) * 0x1p-24f; }

// Each call to next2() draws a fresh shuffled+Owen-scrambled 2D Sobol (0,2)-sequence point,
// i.e. every 2D dimension pair is well stratified across the pixel's samples.
struct Sampler {
  uint32_t index, seed, dim;
  __device__ void init(uint32_t pixel, uint32_t sample_index, uint32_t global_seed) {
    index = sample_index;
    seed = hash_u32(pixel * 0x9e3779b1u ^ hash_u32(global_seed + 0x68bc21ebu));
    dim = 0;
  }
  __device__ float2 next2() {
    uint32_t s = hash_u32(hash_combine(seed, dim++));
    uint32_t i = nested_uniform_scramble(index, s);
    uint32_t x = nested_uniform_scramble(__brev(i), hash_combine(s, 0xa511e9b3u));
    uint32_t y = nested_uniform_scramble(sobol_dim1(i), hash_combine(s, 0x63d83595u));
    return make_float2(u32_to_unit(x), u32_to_unit(y));
  }
  __device__ float next1() {
    uint32_t s = hash_u32(hash_combine(seed, dim++));
    uint32_t i = nested_uniform_scramble(index, s);
    return u32_to_unit(nested_uniform_scramble(__brev(i), hash_combine(s, 0xa511e9b3u)));
  }
};

__device__ __forceinline__ float2 sample_concentric_disk(float2 u) {
  float ox = 2.0f * u.x - 1.0f, oy = 2.0f * u.y - 1.0f;
  if (ox == 0.0f && oy == 0.0f) return make_float2(0.0f, 0.0f);
  float r, theta;
  if (fabsf(ox) > fabsf(oy)) { r = ox; theta = (PT_PI * 0.25f) * (oy / ox); }
  else { r = oy; theta = PT_PI * 0.5f - (PT_PI * 0.25f) * (ox / oy); }
  float s, c;
  __sincosf(theta, &s, &c);
  return make_float2(r * c, r * s);
}

__device__ __forceinline__ float3 sample_cosine_hemisphere(float2 u) {
  float2 d = sample_concentric_disk(u);
  float z = sqrtf(fmaxf(0.0f, 1.0f - d.x * d.x - d.y * d.y));
  return make_float3(d.x, d.y, z);
}

__device__ __forceinline__ float3 sample_uniform_sphere(float2 u) {
  float z = 1.0f - 2.0f * u.x;
  float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
  float s, c;
  __sincosf(2.0f * PT_PI * u.y, &s, &c);
  return make_float3(r * c, r * s, z);
}

// Uniform cone around +z with cos(theta_max)
__device__ __forceinline__ float3 sample_uniform_cone(float2 u, float cos_max) {
  float cos_t = (1.0f - u.x) + u.x * cos_max;
  float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
  float s, c;
  __sincosf(2.0f * PT_PI * u.y, &s, &c);
  return make_float3(c * sin_t, s * sin_t, cos_t);
}

__device__ __forceinline__ float2 sample_triangle(float2 u) {
  // Heitz 2019 low-distortion mapping
  float b0, b1;
  if (u.x < u.y) { b0 = u.x * 0.5f; b1 = u.y - b0; }
  else { b1 = u.y * 0.5f; b0 = u.x - b1; }
  return make_float2(b0, b1);
}

__device__ __forceinline__ float power_heuristic(float a, float b) {
  float a2 = a * a, b2 = b * b;
  return a2 / fmaxf(a2 + b2, 1e-30f);
}

// Wachter & Binder, "A Fast and Robust Method for Avoiding Self-Intersection" (RT Gems ch.6)
__device__ __forceinline__ float3 offset_ray(float3 p, float3 n) {
  const float origin = 1.0f / 32.0f, float_scale = 1.0f / 65536.0f, int_scale = 256.0f;
  int3 of_i = make_int3((int)(int_scale * n.x), (int)(int_scale * n.y), (int)(int_scale * n.z));
  float3 p_i = make_float3(
      __int_as_float(__float_as_int(p.x) + ((p.x < 0) ? -of_i.x : of_i.x)),
      __int_as_float(__float_as_int(p.y) + ((p.y < 0) ? -of_i.y : of_i.y)),
      __int_as_float(__float_as_int(p.z) + ((p.z < 0) ? -of_i.z : of_i.z)));
  return make_float3(fabsf(p.x) < origin ? p.x + float_scale * n.x : p_i.x,
                     fabsf(p.y) < origin ? p.y + float_scale * n.y : p_i.y,
                     fabsf(p.z) < origin ? p.z + float_scale * n.z : p_i.z);
}
