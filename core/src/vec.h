// Small host/device vector math library (float2/float3/float4 from CUDA).
#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__)
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

#define PT_PI 3.14159265358979323846f
#define PT_INV_PI 0.31830988618379067154f
#define PT_INV_2PI 0.15915494309189533577f
#define PT_INV_4PI 0.07957747154594766788f

HD float3 f3(float a) { return make_float3(a, a, a); }
HD float3 f3(float a, float b, float c) { return make_float3(a, b, c); }
HD float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
HD float3 operator/(float3 a, float3 b) { return make_float3(a.x / b.x, a.y / b.y, a.z / b.z); }
HD float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
HD float3 operator*(float s, float3 a) { return make_float3(a.x * s, a.y * s, a.z * s); }
HD float3 operator/(float3 a, float s) { float r = 1.0f / s; return a * r; }
HD float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
HD float3& operator+=(float3& a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
HD float3& operator*=(float3& a, float3 b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; return a; }
HD float3& operator*=(float3& a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }
HD float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
HD float2 operator-(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
HD float2 operator*(float2 a, float s) { return make_float2(a.x * s, a.y * s); }
HD float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD float3 cross(float3 a, float3 b) {
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
HD float length(float3 a) { return sqrtf(dot(a, a)); }
HD float3 normalize(float3 a) { return a * (1.0f / sqrtf(dot(a, a))); }
HD float maxc(float3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
HD float luminance(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
HD float3 lerp(float3 a, float3 b, float t) { return a + (b - a) * t; }
HD float clampf(float x, float a, float b) { return fminf(fmaxf(x, a), b); }
HD float saturate(float x) { return clampf(x, 0.0f, 1.0f); }
HD float sqr(float x) { return x * x; }
HD float3 fmaxf3(float3 a, float b) { return make_float3(fmaxf(a.x, b), fmaxf(a.y, b), fmaxf(a.z, b)); }
HD float3 sqrtf3(float3 a) { return make_float3(sqrtf(a.x), sqrtf(a.y), sqrtf(a.z)); }
HD float3 expf3(float3 a) { return make_float3(expf(a.x), expf(a.y), expf(a.z)); }
HD bool is_black(float3 a) { return a.x <= 0.0f && a.y <= 0.0f && a.z <= 0.0f; }
HD float3 make3(float4 a) { return make_float3(a.x, a.y, a.z); }

// 3x4 row-major affine transform stored as 3 float4 rows.
HD float3 xform_point(const float4* m, float3 p) {
  return make_float3(m[0].x * p.x + m[0].y * p.y + m[0].z * p.z + m[0].w,
                     m[1].x * p.x + m[1].y * p.y + m[1].z * p.z + m[1].w,
                     m[2].x * p.x + m[2].y * p.y + m[2].z * p.z + m[2].w);
}
HD float3 xform_vector(const float4* m, float3 v) {
  return make_float3(m[0].x * v.x + m[0].y * v.y + m[0].z * v.z,
                     m[1].x * v.x + m[1].y * v.y + m[1].z * v.z,
                     m[2].x * v.x + m[2].y * v.y + m[2].z * v.z);
}
// Normal transform: multiply by transpose of the inverse (w2o) 3x3.
HD float3 xform_normal(const float4* w2o, float3 n) {
  return make_float3(w2o[0].x * n.x + w2o[1].x * n.y + w2o[2].x * n.z,
                     w2o[0].y * n.x + w2o[1].y * n.y + w2o[2].y * n.z,
                     w2o[0].z * n.x + w2o[1].z * n.y + w2o[2].z * n.z);
}

// Orthonormal basis (Duff et al. 2017, branchless).
struct Frame {
  float3 t, b, n;
  HD static Frame from_n(float3 n) {
    Frame f;
    float s = copysignf(1.0f, n.z);
    float a = -1.0f / (s + n.z);
    float bb = n.x * n.y * a;
    f.t = make_float3(1.0f + s * n.x * n.x * a, s * bb, -s * n.x);
    f.b = make_float3(bb, s + n.y * n.y * a, -n.y);
    f.n = n;
    return f;
  }
  HD float3 to_local(float3 v) const { return make_float3(dot(v, t), dot(v, b), dot(v, n)); }
  HD float3 to_world(float3 v) const { return t * v.x + b * v.y + n * v.z; }
};
