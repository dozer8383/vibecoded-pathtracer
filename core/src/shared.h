// Data layouts shared between host (renderer.cpp) and device (OptiX programs).
#pragma once
#include <cuda_runtime.h>
#include <optix_types.h>
#include <stdint.h>

namespace ptdev {

enum : uint32_t { GEOM_TRIANGLES = 0, GEOM_SPHERES = 1 };
static constexpr uint32_t NO_TEX = 0xffffffffu;
static constexpr uint32_t NO_MEDIUM = 0xffffffffu;

enum MaterialFlags : uint32_t {
  MAT_EMISSION_TWO_SIDED = 1u << 0,
  MAT_THIN_WALLED = 1u << 1,  // transmission without refraction / interior (leaves, sheets)
};

enum LaunchFlags : uint32_t {
  LAUNCH_SER = 1u << 0,          // Shader Execution Reordering
  LAUNCH_ENV_VISIBLE = 1u << 1,  // environment visible to camera rays
  LAUNCH_AOVS = 1u << 2,         // accumulate albedo/normal guide layers
};

struct MaterialData {
  float3 base_color;
  float metallic;
  float3 emission;  // color * strength
  float roughness;
  float ior;
  float transmission;
  float specular;  // scale on dielectric F0
  float clearcoat;
  float clearcoat_roughness;
  float normal_strength;
  float attenuation_distance;  // Beer-Lambert distance for transmissive interiors (<=0: none)
  uint32_t flags;
  float3 attenuation_color;
  float emission_lum;  // luminance(emission), used for light selection
  uint32_t base_color_tex;
  uint32_t metallic_roughness_tex;  // glTF convention: G = roughness, B = metallic
  uint32_t normal_tex;
  uint32_t emission_tex;
};

struct GeometryData {
  uint32_t type;
  uint32_t num_prims;
  const float3* positions;  // triangles: vertex positions
  const uint3* indices;
  const float3* normals;   // optional
  const float2* uvs;       // optional
  const float4* spheres;   // spheres: xyz = center, w = radius
  const uint32_t* prim_materials;  // optional per-primitive global material ids
};

struct InstanceData {
  float4 o2w[3];
  float4 w2o[3];
  uint32_t geometry;
  uint32_t material;
  float uniform_scale;  // used for sphere lights
  uint32_t hint;        // SER coherence hint (material class)
};

enum : uint32_t { LIGHT_TRIANGLE = 0, LIGHT_SPHERE = 1 };

struct LightData {
  float3 a;  // tri: p0 | sphere: center (world)
  uint32_t type;
  float3 b;  // tri: p1 | sphere: (radius, 0, 0)
  uint32_t material;
  float3 c;  // tri: p2
  uint32_t instance;
  uint32_t prim;
  float weight;  // area * emission luminance
  uint32_t pad[2];
};

struct AliasEntry {
  float prob;
  uint32_t alias;
};

struct CameraData {
  float3 pos;
  float lens_radius;
  float3 u;  // right * tan(fov/2) * aspect
  float focus_dist;
  float3 v;  // up * tan(fov/2)
  float pad0;
  float3 w;  // forward (unit)
  float pad1;
};

struct LaunchParams {
  OptixTraversableHandle handle;
  float4* accum;          // rgb = radiance sum, a = alpha sum
  float4* accum_albedo;
  float4* accum_normal;
  uint32_t width, height;
  uint32_t sample_offset;  // samples already accumulated
  uint32_t spp;            // samples this launch
  uint32_t seed;
  uint32_t max_depth;
  uint32_t rr_depth;
  float clamp_indirect;  // 0 = off
  uint32_t flags;
  CameraData cam;

  const MaterialData* materials;
  const GeometryData* geometries;
  const InstanceData* instances;
  const cudaTextureObject_t* textures;

  const LightData* lights;
  const AliasEntry* light_alias;
  uint32_t num_lights;
  float light_total_weight;

  // environment
  cudaTextureObject_t env_tex;
  const float* env_marginal_cdf;     // env_h + 1
  const float* env_conditional_cdf;  // env_h * (env_w + 1)
  const float* env_func;             // env_w * env_h (luminance * sin(theta))
  float env_pdf_norm;                // (w*h) / sum(func)
  uint32_t env_w, env_h;
  uint32_t has_env_tex;
  float3 env_color;  // multiplier (or constant background if no texture)
  float env_rotation;  // fraction of a full turn around +Y

  // sun (directional light with angular radius)
  float3 sun_dir;  // towards the sun
  float sun_cos_max;
  float3 sun_radiance;
  uint32_t sun_enabled;

  // light category selection probabilities
  float p_sun, p_env, p_emit;

  // GGX single-scattering directional albedo E(roughness, cos) for energy compensation
  const float* ggx_albedo_lut;  // GGX_LUT_SIZE x GGX_LUT_SIZE, row = roughness
};

static constexpr int GGX_LUT_SIZE = 32;

}  // namespace ptdev
