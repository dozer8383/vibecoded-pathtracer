#pragma once
#include <cuda_runtime.h>

namespace ptk {
void resolve(const float4* accum, float4* out, int n, float inv, cudaStream_t s);
void resolve_normal(const float4* accum, float4* out, int n, cudaStream_t s);
void tonemap(const float4* hdr, uchar4* ldr, int n, float exposure, int op, int srgb, cudaStream_t s);
}  // namespace ptk
