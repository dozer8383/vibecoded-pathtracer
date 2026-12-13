// Host side of the path tracer: OptiX context/pipeline, acceleration structures, scene state,
// light/environment importance sampling tables, accumulation and denoising.
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "kernels.h"
#include "pt/renderer.h"
#include "shared.h"
#include "vec.h"

extern "C" const unsigned char pt_device_ir[];
extern "C" const size_t pt_device_ir_size;

namespace pt {

#define CUDA_CHECK(x)                                                                            \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      std::ostringstream os_;                                                                    \
      os_ << "CUDA error " << cudaGetErrorString(e_) << " at " << __FILE__ << ":" << __LINE__;  \
      throw std::runtime_error(os_.str());                                                       \
    }                                                                                            \
  } while (0)

#define OPTIX_CHECK(x)                                                                            \
  do {                                                                                            \
    OptixResult r_ = (x);                                                                         \
    if (r_ != OPTIX_SUCCESS) {                                                                    \
      std::ostringstream os_;                                                                     \
      os_ << "OptiX error " << optixGetErrorName(r_) << " (" << optixGetErrorString(r_) << ") at " \
          << __FILE__ << ":" << __LINE__;                                                         \
      throw std::runtime_error(os_.str());                                                        \
    }                                                                                             \
  } while (0)

// ------------------------------------------------------------------------------------------------
struct DeviceBuffer {
  void* ptr = nullptr;
  size_t size = 0;
  static size_t& total() { static size_t t = 0; return t; }
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept : ptr(o.ptr), size(o.size) { o.ptr = nullptr; o.size = 0; }
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) { free(); ptr = o.ptr; size = o.size; o.ptr = nullptr; o.size = 0; }
    return *this;
  }
  ~DeviceBuffer() { free(); }
  void free() {
    if (ptr) { cudaFree(ptr); total() -= size; }
    ptr = nullptr;
    size = 0;
  }
  void alloc(size_t n) {
    if (n == size && ptr) return;
    free();
    if (n == 0) return;
    CUDA_CHECK(cudaMalloc(&ptr, n));
    size = n;
    total() += n;
  }
  void reserve(size_t n) {  // grow-only
    if (n > size) alloc(std::max(n, size + size / 2));
  }
  void upload(const void* src, size_t n, cudaStream_t s = 0) {
    reserve(n);
    if (n) CUDA_CHECK(cudaMemcpyAsync(ptr, src, n, cudaMemcpyHostToDevice, s));
  }
  template <class T> void upload_vec(const std::vector<T>& v, cudaStream_t s = 0) { upload(v.data(), v.size() * sizeof(T), s); }
  CUdeviceptr dptr() const { return reinterpret_cast<CUdeviceptr>(ptr); }
  template <class T> T* as() const { return reinterpret_cast<T*>(ptr); }
};

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
  char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct HostGeometry {
  bool alive = false;
  uint32_t type = ptdev::GEOM_TRIANGLES;
  std::vector<float3> positions, normals;
  std::vector<float2> uvs;
  std::vector<uint3> indices;
  std::vector<float4> spheres;
  std::vector<uint32_t> prim_materials;
  DeviceBuffer d_pos, d_idx, d_nrm, d_uv, d_sph, d_pm, d_gas;
  OptixTraversableHandle gas = 0;
  uint32_t num_prims() const { return type == ptdev::GEOM_TRIANGLES ? (uint32_t)indices.size() : (uint32_t)spheres.size(); }
};

struct HostInstance {
  bool alive = false;
  bool visible = true;
  uint32_t geometry = 0;
  uint32_t material = 0;
  float xf[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
};

struct HostTexture {
  bool alive = false;
  cudaArray_t array = nullptr;
  cudaTextureObject_t tex = 0;
};

static void invert_3x4(const float* m, float* out) {
  float a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], i = m[10];
  float A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  float det = a * A + b * B + c * C;
  if (std::fabs(det) < 1e-30f) det = 1e-30f;
  float inv = 1.0f / det;
  float r[9] = {A * inv, -(b * i - c * h) * inv, (b * f - c * e) * inv,
                B * inv, (a * i - c * g) * inv, -(a * f - c * d) * inv,
                C * inv, -(a * h - b * g) * inv, (a * e - b * d) * inv};
  float t[3] = {m[3], m[7], m[11]};
  for (int row = 0; row < 3; ++row) {
    out[row * 4 + 0] = r[row * 3 + 0];
    out[row * 4 + 1] = r[row * 3 + 1];
    out[row * 4 + 2] = r[row * 3 + 2];
    out[row * 4 + 3] = -(r[row * 3 + 0] * t[0] + r[row * 3 + 1] * t[1] + r[row * 3 + 2] * t[2]);
  }
}

static float3 xf_point(const float* m, float3 p) {
  return make_float3(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
                     m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]);
}

static void build_alias(const std::vector<float>& w, std::vector<ptdev::AliasEntry>& out) {
  size_t n = w.size();
  out.assign(n, {1.0f, 0});
  double sum = 0;
  for (float x : w) sum += x;
  if (n == 0 || sum <= 0) return;
  std::vector<double> p(n);
  std::vector<uint32_t> small, large;
  for (size_t i = 0; i < n; ++i) {
    p[i] = w[i] * n / sum;
    (p[i] < 1.0 ? small : large).push_back((uint32_t)i);
    out[i].alias = (uint32_t)i;
  }
  while (!small.empty() && !large.empty()) {
    uint32_t s = small.back(); small.pop_back();
    uint32_t l = large.back();
    out[s].prob = (float)p[s];
    out[s].alias = l;
    p[l] = (p[l] + p[s]) - 1.0;
    if (p[l] < 1.0) { large.pop_back(); small.push_back(l); }
  }
  for (uint32_t i : large) out[i].prob = 1.0f;
  for (uint32_t i : small) out[i].prob = 1.0f;
}

// Directional albedo of single-scattering GGX (F = 1), integrated with stratified VNDF sampling:
// E(mu) = E_m~VNDF[ G2(wo, wi) / G1(wo) ].
static std::vector<float> compute_ggx_albedo_lut() {
  const int N = ptdev::GGX_LUT_SIZE, S = 64;
  std::vector<float> lut(N * N);
  for (int ri = 0; ri < N; ++ri) {
    float rough = (float)ri / (N - 1);
    float alpha = std::max(rough * rough, 1e-3f), a2 = alpha * alpha;
    auto lambda = [&](float c) {
      float c2 = c * c;
      return c2 <= 0 ? 1e30f : 0.5f * (std::sqrt(1.0f + a2 * (1.0f - c2) / c2) - 1.0f);
    };
    for (int mi = 0; mi < N; ++mi) {
      float mu = std::max((float)mi / (N - 1), 1e-3f);
      float3 wo = make_float3(std::sqrt(1 - mu * mu), 0, mu);
      float g1o = 1.0f / (1.0f + lambda(mu));
      double acc = 0;
      for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j) {
          float u0 = (i + 0.5f) / S, u1 = (j + 0.5f) / S;
          float3 ws = normalize(make_float3(wo.x * alpha, wo.y * alpha, wo.z));
          float phi = 2.0f * PT_PI * u0;
          float z = (1.0f - u1) * (1.0f + ws.z) - ws.z;
          float st = std::sqrt(std::max(0.0f, 1.0f - z * z));
          float3 h = make_float3(st * std::cos(phi) + ws.x, st * std::sin(phi) + ws.y, z + ws.z);
          float3 m = normalize(make_float3(h.x * alpha, h.y * alpha, std::max(h.z, 1e-7f)));
          float3 wi = m * (2.0f * dot(wo, m)) - wo;
          if (wi.z <= 0) continue;
          acc += (1.0f / (1.0f + lambda(mu) + lambda(wi.z))) / g1o;
        }
      lut[ri * N + mi] = (float)(acc / (S * S));
    }
  }
  return lut;
}

static void optix_log(unsigned level, const char* tag, const char* msg, void*) {
  if (level <= 2) fprintf(stderr, "[optix][%u][%s] %s\n", level, tag, msg);
}

// ------------------------------------------------------------------------------------------------
struct Renderer::Impl {
  int width = 0, height = 0;
  cudaStream_t stream = nullptr;
  OptixDeviceContext ctx = nullptr;
  OptixModule module = nullptr;
  OptixProgramGroup pg_raygen = nullptr, pg_miss = nullptr, pg_hit_tri = nullptr, pg_hit_sphere = nullptr;
  OptixPipeline pipeline = nullptr;
  OptixShaderBindingTable sbt = {};
  DeviceBuffer d_sbt_raygen, d_sbt_miss, d_sbt_hit;
  OptixModuleCompileOptions mco = {};
  OptixPipelineCompileOptions pco = {};
  const unsigned gas_build_flags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;

  // scene
  std::vector<HostGeometry> geoms;
  std::vector<HostInstance> insts;
  std::vector<Material> materials;
  std::vector<HostTexture> textures;
  std::vector<uint32_t> free_geoms, free_insts;

  bool dirty_ias = true, dirty_geoms = true, dirty_materials = true, dirty_lights = true, dirty_textures = true;
  bool dirty_env = true;

  DeviceBuffer d_ias, d_ias_temp, d_optix_instances, d_instances, d_geoms, d_materials, d_textures;
  DeviceBuffer d_lights, d_alias, d_ggx_lut;
  OptixTraversableHandle ias = 0;
  uint32_t num_lights = 0;
  float light_total = 0.0f;

  // environment
  std::vector<float> env_rgb;  // RGBA
  int env_w = 0, env_h = 0;
  cudaArray_t env_array = nullptr;
  cudaTextureObject_t env_tex = 0;
  DeviceBuffer d_env_marginal, d_env_conditional, d_env_func;
  float env_pdf_norm = 0.0f;
  Environment env;
  Sun sun;

  Camera cam;
  Settings settings;

  // last-render snapshots for automatic reset
  Camera last_cam;
  Settings last_settings;
  Environment last_env;
  Sun last_sun;
  bool force_reset = true;

  // framebuffers
  DeviceBuffer d_accum, d_accum_albedo, d_accum_normal, d_hdr, d_albedo, d_normal, d_denoised, d_ldr, d_params;
  uint32_t samples = 0;
  uint32_t aov_samples = 0;
  double ms_per_spp = 0.0;                    // running estimate for auto launch batching
  static constexpr double kAutoLaunchMs = 25.0;
  double last_ms = 0, last_sps = 0;

  // denoiser
  OptixDenoiser denoiser = nullptr;
  DeviceBuffer d_den_state, d_den_scratch, d_den_intensity;
  int den_w = 0, den_h = 0;

  // ------------------------------------------------------------------------------------------
  void init(int w, int h, int device) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaFree(0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    OPTIX_CHECK(optixInit());
    OptixDeviceContextOptions o = {};
    o.logCallbackFunction = optix_log;
    o.logCallbackLevel = 2;
    OPTIX_CHECK(optixDeviceContextCreate(0, &o, &ctx));
    create_pipeline();
    materials.push_back(Material{});  // material 0: default
    d_ggx_lut.upload_vec(compute_ggx_albedo_lut(), stream);
    resize(w, h);
  }

  void destroy() {
    if (denoiser) optixDenoiserDestroy(denoiser);
    for (auto& t : textures) free_texture(t);
    free_env_tex();
    if (pipeline) optixPipelineDestroy(pipeline);
    for (auto pg : {pg_raygen, pg_miss, pg_hit_tri, pg_hit_sphere})
      if (pg) optixProgramGroupDestroy(pg);
    if (module) optixModuleDestroy(module);
    if (ctx) optixDeviceContextDestroy(ctx);
    if (stream) cudaStreamDestroy(stream);
  }

  void create_pipeline() {
    mco.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    if (const char* e = getenv("PT_MAX_REGS")) mco.maxRegisterCount = atoi(e);
    mco.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    pco.usesMotionBlur = 0;
    pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pco.numPayloadValues = 0;
    pco.numAttributeValues = 2;
    pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "params";
    pco.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

    char log[4096];
    size_t log_size = sizeof(log);
    OptixResult r = optixModuleCreate(ctx, &mco, &pco, reinterpret_cast<const char*>(pt_device_ir), pt_device_ir_size,
                                      log, &log_size, &module);
    if (r != OPTIX_SUCCESS) throw std::runtime_error(std::string("optixModuleCreate failed: ") + log);

    OptixProgramGroupOptions pgo = {};
    OptixProgramGroupDesc desc[4] = {};
    desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[0].raygen.module = module;
    desc[0].raygen.entryFunctionName = "__raygen__pathtrace";
    desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    desc[1].miss.module = module;
    desc[1].miss.entryFunctionName = "__miss__noop";
    desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    desc[2].hitgroup.moduleCH = module;
    desc[2].hitgroup.entryFunctionNameCH = "__closesthit__noop";
    desc[3].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    desc[3].hitgroup.moduleCH = module;
    desc[3].hitgroup.entryFunctionNameCH = "__closesthit__noop";
    desc[3].hitgroup.moduleIS = module;
    desc[3].hitgroup.entryFunctionNameIS = "__intersection__sphere";
    OptixProgramGroup pgs[4];
    log_size = sizeof(log);
    r = optixProgramGroupCreate(ctx, desc, 4, &pgo, log, &log_size, pgs);
    if (r != OPTIX_SUCCESS) throw std::runtime_error(std::string("optixProgramGroupCreate failed: ") + log);
    pg_raygen = pgs[0]; pg_miss = pgs[1]; pg_hit_tri = pgs[2]; pg_hit_sphere = pgs[3];

    OptixPipelineLinkOptions plo = {};
    plo.maxTraceDepth = 1;
    log_size = sizeof(log);
    r = optixPipelineCreate(ctx, &pco, &plo, pgs, 4, log, &log_size, &pipeline);
    if (r != OPTIX_SUCCESS) throw std::runtime_error(std::string("optixPipelineCreate failed: ") + log);

    OptixStackSizes ss = {};
    for (auto pg : pgs) OPTIX_CHECK(optixUtilAccumulateStackSizes(pg, &ss, pipeline));
    unsigned dc_trav, dc_state, cont;
    OPTIX_CHECK(optixUtilComputeStackSizes(&ss, 1, 0, 0, &dc_trav, &dc_state, &cont));
    OPTIX_CHECK(optixPipelineSetStackSize(pipeline, dc_trav, dc_state, cont, 2));

    SbtRecord rg, ms, hit[2];
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_raygen, &rg));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_miss, &ms));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_hit_tri, &hit[0]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_hit_sphere, &hit[1]));
    d_sbt_raygen.upload(&rg, sizeof(rg));
    d_sbt_miss.upload(&ms, sizeof(ms));
    d_sbt_hit.upload(hit, sizeof(hit));
    sbt.raygenRecord = d_sbt_raygen.dptr();
    sbt.missRecordBase = d_sbt_miss.dptr();
    sbt.missRecordStrideInBytes = sizeof(SbtRecord);
    sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = d_sbt_hit.dptr();
    sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
    sbt.hitgroupRecordCount = 2;
  }

  void resize(int w, int h) {
    if (w <= 0 || h <= 0) throw std::invalid_argument("resolution must be positive");
    width = w;
    height = h;
    size_t n = (size_t)w * h;
    d_accum.alloc(n * sizeof(float4));
    d_accum_albedo.alloc(n * sizeof(float4));
    d_accum_normal.alloc(n * sizeof(float4));
    d_hdr.alloc(n * sizeof(float4));
    d_albedo.alloc(n * sizeof(float4));
    d_normal.alloc(n * sizeof(float4));
    d_denoised.alloc(n * sizeof(float4));
    d_ldr.alloc(n * sizeof(uchar4));
    d_params.alloc(sizeof(ptdev::LaunchParams));
    force_reset = true;
    ms_per_spp = 0.0;
  }

  // ------------------------------------------------------------------------------------------
  void build_gas(HostGeometry& g) {
    OptixBuildInput bi = {};
    unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    CUdeviceptr vb;
    DeviceBuffer aabbs;
    if (g.type == ptdev::GEOM_TRIANGLES) {
      vb = g.d_pos.dptr();
      bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
      bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
      bi.triangleArray.vertexStrideInBytes = sizeof(float3);
      bi.triangleArray.numVertices = (unsigned)g.positions.size();
      bi.triangleArray.vertexBuffers = &vb;
      bi.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
      bi.triangleArray.indexStrideInBytes = sizeof(uint3);
      bi.triangleArray.numIndexTriplets = (unsigned)g.indices.size();
      bi.triangleArray.indexBuffer = g.d_idx.dptr();
      bi.triangleArray.flags = &flags;
      bi.triangleArray.numSbtRecords = 1;
    } else {
      std::vector<OptixAabb> boxes(g.spheres.size());
      for (size_t i = 0; i < boxes.size(); ++i) {
        const float4 s = g.spheres[i];
        boxes[i] = {s.x - s.w, s.y - s.w, s.z - s.w, s.x + s.w, s.y + s.w, s.z + s.w};
      }
      aabbs.upload_vec(boxes, stream);
      vb = aabbs.dptr();
      bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
      bi.customPrimitiveArray.aabbBuffers = &vb;
      bi.customPrimitiveArray.numPrimitives = (unsigned)boxes.size();
      bi.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
      bi.customPrimitiveArray.flags = &flags;
      bi.customPrimitiveArray.numSbtRecords = 1;
    }
    OptixAccelBuildOptions ao = {};
    ao.buildFlags = gas_build_flags;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &sizes));
    DeviceBuffer temp, out, compacted_size;
    temp.alloc(sizes.tempSizeInBytes);
    out.alloc(sizes.outputSizeInBytes);
    compacted_size.alloc(sizeof(uint64_t));
    OptixAccelEmitDesc emit = {};
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = compacted_size.dptr();
    OptixTraversableHandle handle;
    OPTIX_CHECK(optixAccelBuild(ctx, stream, &ao, &bi, 1, temp.dptr(), temp.size, out.dptr(), out.size, &handle, &emit, 1));
    uint64_t csize = 0;
    CUDA_CHECK(cudaMemcpyAsync(&csize, compacted_size.ptr, sizeof(csize), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (csize > 0 && csize < out.size) {
      g.d_gas.alloc(csize);
      OPTIX_CHECK(optixAccelCompact(ctx, stream, handle, g.d_gas.dptr(), csize, &g.gas));
      CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
      g.d_gas = std::move(out);
      g.gas = handle;
    }
  }

  uint32_t alloc_geom() {
    if (!free_geoms.empty()) { uint32_t i = free_geoms.back(); free_geoms.pop_back(); return i; }
    geoms.emplace_back();
    return (uint32_t)geoms.size() - 1;
  }

  void check_prim_materials(const uint32_t* pm, size_t n) {
    if (!pm) return;
    for (size_t i = 0; i < n; ++i)
      if (pm[i] >= materials.size()) throw std::out_of_range("prim_materials references unknown material id");
  }

  uint32_t add_mesh(const float* pos, size_t nv, const uint32_t* idx, size_t nt, const float* nrm, const float* uv,
                    const uint32_t* pm) {
    if (!pos || !idx || nv == 0 || nt == 0) throw std::invalid_argument("mesh needs vertices and triangles");
    for (size_t i = 0; i < nt * 3; ++i)
      if (idx[i] >= nv) throw std::out_of_range("triangle index out of range");
    check_prim_materials(pm, nt);
    uint32_t id = alloc_geom();
    HostGeometry& g = geoms[id];
    g = HostGeometry{};
    g.alive = true;
    g.type = ptdev::GEOM_TRIANGLES;
    g.positions.assign(reinterpret_cast<const float3*>(pos), reinterpret_cast<const float3*>(pos) + nv);
    g.indices.assign(reinterpret_cast<const uint3*>(idx), reinterpret_cast<const uint3*>(idx) + nt);
    if (nrm) g.normals.assign(reinterpret_cast<const float3*>(nrm), reinterpret_cast<const float3*>(nrm) + nv);
    if (uv) g.uvs.assign(reinterpret_cast<const float2*>(uv), reinterpret_cast<const float2*>(uv) + nv);
    if (pm) g.prim_materials.assign(pm, pm + nt);
    g.d_pos.upload_vec(g.positions, stream);
    g.d_idx.upload_vec(g.indices, stream);
    if (nrm) g.d_nrm.upload_vec(g.normals, stream);
    if (uv) g.d_uv.upload_vec(g.uvs, stream);
    if (pm) g.d_pm.upload_vec(g.prim_materials, stream);
    build_gas(g);
    dirty_geoms = true;
    return id;
  }

  uint32_t add_spheres(const float* s, size_t n, const uint32_t* pm) {
    if (!s || n == 0) throw std::invalid_argument("need at least one sphere");
    check_prim_materials(pm, n);
    uint32_t id = alloc_geom();
    HostGeometry& g = geoms[id];
    g = HostGeometry{};
    g.alive = true;
    g.type = ptdev::GEOM_SPHERES;
    g.spheres.assign(reinterpret_cast<const float4*>(s), reinterpret_cast<const float4*>(s) + n);
    for (size_t i = 0; i < n; ++i) g.spheres[i].w = std::fabs(g.spheres[i].w);
    if (pm) g.prim_materials.assign(pm, pm + n);
    g.d_sph.upload_vec(g.spheres, stream);
    if (pm) g.d_pm.upload_vec(g.prim_materials, stream);
    build_gas(g);
    dirty_geoms = true;
    return id;
  }

  HostGeometry& geom(uint32_t id) {
    if (id >= geoms.size() || !geoms[id].alive) throw std::out_of_range("invalid geometry id");
    return geoms[id];
  }
  HostInstance& inst(uint32_t id) {
    if (id >= insts.size() || !insts[id].alive) throw std::out_of_range("invalid instance id");
    return insts[id];
  }
  void check_material(uint32_t id) const {
    if (id >= materials.size()) throw std::out_of_range("invalid material id");
  }

  void remove_geometry(uint32_t id) {
    geom(id);
    for (uint32_t i = 0; i < insts.size(); ++i)
      if (insts[i].alive && insts[i].geometry == id) remove_instance(i);
    geoms[id] = HostGeometry{};
    free_geoms.push_back(id);
    dirty_geoms = dirty_ias = dirty_lights = true;
  }

  uint32_t add_instance(uint32_t g, uint32_t m, const float* xf) {
    geom(g);
    check_material(m);
    uint32_t id;
    if (!free_insts.empty()) { id = free_insts.back(); free_insts.pop_back(); }
    else { insts.emplace_back(); id = (uint32_t)insts.size() - 1; }
    HostInstance& in = insts[id];
    in = HostInstance{};
    in.alive = true;
    in.geometry = g;
    in.material = m;
    if (xf) std::memcpy(in.xf, xf, sizeof(in.xf));
    dirty_ias = dirty_lights = true;
    return id;
  }

  void remove_instance(uint32_t id) {
    inst(id);
    insts[id] = HostInstance{};
    free_insts.push_back(id);
    dirty_ias = dirty_lights = true;
  }

  // ------------------------------------------------------------------------------------------
  void free_texture(HostTexture& t) {
    if (t.tex) cudaDestroyTextureObject(t.tex);
    if (t.array) cudaFreeArray(t.array);
    t = HostTexture{};
  }

  static void make_texture(const void* data, int w, int h, int ch, bool is_float, bool srgb, bool wrap_v,
                           cudaArray_t& array, cudaTextureObject_t& tex) {
    if (ch < 1 || ch > 4) throw std::invalid_argument("texture channels must be 1..4");
    size_t n = (size_t)w * h;
    cudaChannelFormatDesc fd;
    std::vector<uint8_t> staging;
    size_t pitch;
    if (is_float) {
      const float* src = static_cast<const float*>(data);
      std::vector<float4> px(n);
      for (size_t i = 0; i < n; ++i) {
        const float* p = src + i * ch;
        float r = p[0], g = ch > 1 ? p[1] : (ch == 1 ? r : 0.f), b = ch > 2 ? p[2] : (ch == 1 ? r : 0.f);
        float a = ch == 4 ? p[3] : 1.0f;
        if (ch == 2) { g = p[1]; b = 0.f; }
        px[i] = make_float4(r, g, b, a);
      }
      staging.resize(n * sizeof(float4));
      std::memcpy(staging.data(), px.data(), staging.size());
      fd = cudaCreateChannelDesc<float4>();
      pitch = w * sizeof(float4);
    } else {
      const uint8_t* src = static_cast<const uint8_t*>(data);
      staging.resize(n * 4);
      for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = src + i * ch;
        uint8_t r = p[0], g = ch > 1 ? p[1] : r, b = ch > 2 ? p[2] : (ch == 1 ? r : 0);
        if (ch == 2) b = 0;
        staging[i * 4 + 0] = r; staging[i * 4 + 1] = g; staging[i * 4 + 2] = b;
        staging[i * 4 + 3] = ch == 4 ? p[3] : 255;
      }
      fd = cudaCreateChannelDesc<uchar4>();
      pitch = w * 4;
    }
    CUDA_CHECK(cudaMallocArray(&array, &fd, w, h));
    CUDA_CHECK(cudaMemcpy2DToArray(array, 0, 0, staging.data(), pitch, pitch, h, cudaMemcpyHostToDevice));
    cudaResourceDesc rd = {};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = array;
    cudaTextureDesc td = {};
    td.addressMode[0] = cudaAddressModeWrap;
    td.addressMode[1] = wrap_v ? cudaAddressModeWrap : cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = is_float ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    td.sRGB = (!is_float && srgb) ? 1 : 0;
    CUDA_CHECK(cudaCreateTextureObject(&tex, &rd, &td, nullptr));
  }

  uint32_t add_texture(const void* data, int w, int h, int ch, bool is_float, bool srgb) {
    if (!data || w <= 0 || h <= 0) throw std::invalid_argument("invalid texture");
    HostTexture t;
    make_texture(data, w, h, ch, is_float, srgb, true, t.array, t.tex);
    t.alive = true;
    for (uint32_t i = 0; i < textures.size(); ++i)
      if (!textures[i].alive) { textures[i] = t; dirty_textures = dirty_materials = true; return i; }
    textures.push_back(t);
    dirty_textures = dirty_materials = true;
    return (uint32_t)textures.size() - 1;
  }

  void free_env_tex() {
    if (env_tex) cudaDestroyTextureObject(env_tex);
    if (env_array) cudaFreeArray(env_array);
    env_tex = 0;
    env_array = nullptr;
  }

  void set_env_map(const float* data, int w, int h, int ch) {
    if (!data || w <= 0 || h <= 0 || ch < 3) throw std::invalid_argument("environment map must be RGB/RGBA float");
    free_env_tex();
    env_w = w;
    env_h = h;
    make_texture(data, w, h, ch, true, false, false, env_array, env_tex);
    // importance sampling tables: luminance * sin(theta)
    std::vector<float> func((size_t)w * h);
    std::vector<float> cond((size_t)h * (w + 1));
    std::vector<float> marg(h + 1);
    std::vector<double> row_sum(h);
    double total = 0;
    for (int y = 0; y < h; ++y) {
      float sin_t = std::sin(PT_PI * (y + 0.5f) / h);
      double rs = 0;
      float* c = &cond[(size_t)y * (w + 1)];
      c[0] = 0;
      for (int x = 0; x < w; ++x) {
        const float* p = data + ((size_t)y * w + x) * ch;
        float l = std::max(0.0f, 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]);
        float f = (l + 1e-6f) * sin_t;
        func[(size_t)y * w + x] = f;
        rs += f;
        c[x + 1] = (float)rs;
      }
      for (int x = 1; x <= w; ++x) c[x] = rs > 0 ? (float)(c[x] / rs) : (float)x / w;
      c[w] = 1.0f;
      row_sum[y] = rs;
      total += rs;
    }
    marg[0] = 0;
    double acc = 0;
    for (int y = 0; y < h; ++y) { acc += row_sum[y]; marg[y + 1] = (float)(acc / total); }
    marg[h] = 1.0f;
    env_pdf_norm = (float)((double)w * h / total);
    d_env_func.upload_vec(func, stream);
    d_env_conditional.upload_vec(cond, stream);
    d_env_marginal.upload_vec(marg, stream);
    dirty_env = true;
    force_reset = true;
  }

  // ------------------------------------------------------------------------------------------
  ptdev::MaterialData to_gpu(const Material& m) const {
    ptdev::MaterialData g = {};
    auto c3 = [](const float* v) { return make_float3(v[0], v[1], v[2]); };
    auto tex = [&](int32_t t) -> uint32_t {
      return (t >= 0 && (size_t)t < textures.size() && textures[t].alive) ? (uint32_t)t : ptdev::NO_TEX;
    };
    g.base_color = c3(m.base_color);
    g.metallic = std::clamp(m.metallic, 0.0f, 1.0f);
    g.roughness = std::clamp(m.roughness, 0.0f, 1.0f);
    g.ior = std::max(m.ior, 1.0001f);
    g.transmission = std::clamp(m.transmission, 0.0f, 1.0f);
    g.specular = std::max(m.specular, 0.0f);
    g.clearcoat = std::clamp(m.clearcoat, 0.0f, 1.0f);
    g.clearcoat_roughness = std::clamp(m.clearcoat_roughness, 0.0f, 1.0f);
    g.emission = c3(m.emission) * m.emission_strength;
    g.emission_lum = std::max(0.0f, luminance(g.emission));
    g.normal_strength = m.normal_strength;
    g.attenuation_color = c3(m.attenuation_color);
    g.attenuation_distance = m.attenuation_distance;
    g.flags = (m.emission_two_sided ? ptdev::MAT_EMISSION_TWO_SIDED : 0u) | (m.thin_walled ? ptdev::MAT_THIN_WALLED : 0u);
    g.base_color_tex = tex(m.base_color_texture);
    g.metallic_roughness_tex = tex(m.metallic_roughness_texture);
    g.normal_tex = tex(m.normal_texture);
    g.emission_tex = tex(m.emission_texture);
    return g;
  }

  static uint32_t material_hint(const Material& m) {
    if (m.transmission > 0.0f) return 2;
    if (m.metallic > 0.5f) return 1;
    return 0;
  }

  void sync_scene() {
    if (dirty_textures) {
      std::vector<cudaTextureObject_t> t(std::max<size_t>(1, textures.size()), 0);
      for (size_t i = 0; i < textures.size(); ++i) t[i] = textures[i].tex;
      d_textures.upload_vec(t, stream);
      dirty_textures = false;
    }
    if (dirty_materials) {
      std::vector<ptdev::MaterialData> m(materials.size());
      for (size_t i = 0; i < materials.size(); ++i) m[i] = to_gpu(materials[i]);
      d_materials.upload_vec(m, stream);
      dirty_materials = false;
      dirty_ias = true;  // instance hints depend on materials
    }
    if (dirty_geoms) {
      std::vector<ptdev::GeometryData> gd(std::max<size_t>(1, geoms.size()));
      for (size_t i = 0; i < geoms.size(); ++i) {
        const HostGeometry& g = geoms[i];
        ptdev::GeometryData& o = gd[i];
        o = {};
        if (!g.alive) continue;
        o.type = g.type;
        o.num_prims = g.num_prims();
        o.positions = g.d_pos.as<const float3>();
        o.indices = g.d_idx.as<const uint3>();
        o.normals = g.normals.empty() ? nullptr : g.d_nrm.as<const float3>();
        o.uvs = g.uvs.empty() ? nullptr : g.d_uv.as<const float2>();
        o.spheres = g.d_sph.as<const float4>();
        o.prim_materials = g.prim_materials.empty() ? nullptr : g.d_pm.as<const uint32_t>();
      }
      d_geoms.upload_vec(gd, stream);
      dirty_geoms = false;
    }
    if (dirty_ias) {
      build_ias();
      dirty_ias = false;
    }
    if (dirty_lights) {
      build_lights();
      dirty_lights = false;
    }
  }

  void build_ias() {
    std::vector<ptdev::InstanceData> idata(std::max<size_t>(1, insts.size()));
    std::vector<OptixInstance> oi;
    oi.reserve(insts.size());
    for (uint32_t i = 0; i < insts.size(); ++i) {
      const HostInstance& in = insts[i];
      ptdev::InstanceData& d = idata[i];
      d = {};
      if (!in.alive) continue;
      float w2o[12];
      invert_3x4(in.xf, w2o);
      for (int r = 0; r < 3; ++r) {
        d.o2w[r] = make_float4(in.xf[r * 4], in.xf[r * 4 + 1], in.xf[r * 4 + 2], in.xf[r * 4 + 3]);
        d.w2o[r] = make_float4(w2o[r * 4], w2o[r * 4 + 1], w2o[r * 4 + 2], w2o[r * 4 + 3]);
      }
      d.geometry = in.geometry;
      d.material = in.material;
      float sx = std::sqrt(in.xf[0] * in.xf[0] + in.xf[4] * in.xf[4] + in.xf[8] * in.xf[8]);
      float sy = std::sqrt(in.xf[1] * in.xf[1] + in.xf[5] * in.xf[5] + in.xf[9] * in.xf[9]);
      float sz = std::sqrt(in.xf[2] * in.xf[2] + in.xf[6] * in.xf[6] + in.xf[10] * in.xf[10]);
      d.uniform_scale = (sx + sy + sz) / 3.0f;
      d.hint = material_hint(materials[in.material]);
      if (!in.visible) continue;
      const HostGeometry& g = geoms[in.geometry];
      OptixInstance o = {};
      std::memcpy(o.transform, in.xf, sizeof(o.transform));
      o.instanceId = i;
      o.sbtOffset = g.type == ptdev::GEOM_SPHERES ? 1 : 0;
      o.visibilityMask = 0xFF;
      o.flags = OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT;
      o.traversableHandle = g.gas;
      oi.push_back(o);
    }
    d_instances.upload_vec(idata, stream);
    if (oi.empty()) {
      ias = 0;
      return;
    }
    d_optix_instances.upload_vec(oi, stream);
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    bi.instanceArray.instances = d_optix_instances.dptr();
    bi.instanceArray.numInstances = (unsigned)oi.size();
    OptixAccelBuildOptions ao = {};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &sizes));
    d_ias_temp.reserve(sizes.tempSizeInBytes);
    d_ias.reserve(sizes.outputSizeInBytes);
    OPTIX_CHECK(optixAccelBuild(ctx, stream, &ao, &bi, 1, d_ias_temp.dptr(), d_ias_temp.size, d_ias.dptr(), d_ias.size,
                                &ias, nullptr, 0));
  }

  void build_lights() {
    std::vector<ptdev::MaterialData> gm(materials.size());
    for (size_t i = 0; i < materials.size(); ++i) gm[i] = to_gpu(materials[i]);
    std::vector<ptdev::LightData> lights;
    for (uint32_t ii = 0; ii < insts.size(); ++ii) {
      const HostInstance& in = insts[ii];
      if (!in.alive || !in.visible) continue;
      const HostGeometry& g = geoms[in.geometry];
      bool per_prim = !g.prim_materials.empty();
      if (!per_prim && gm[in.material].emission_lum <= 0.0f) continue;
      float w2o[12];
      invert_3x4(in.xf, w2o);
      uint32_t n = g.num_prims();
      for (uint32_t p = 0; p < n; ++p) {
        uint32_t mid = per_prim ? g.prim_materials[p] : in.material;
        float lum = gm[mid].emission_lum;
        if (lum <= 0.0f) continue;
        ptdev::LightData L = {};
        L.material = mid;
        L.instance = ii;
        L.prim = p;
        if (g.type == ptdev::GEOM_TRIANGLES) {
          uint3 t = g.indices[p];
          float3 a = xf_point(in.xf, g.positions[t.x]);
          float3 b = xf_point(in.xf, g.positions[t.y]);
          float3 c = xf_point(in.xf, g.positions[t.z]);
          float3 cr = cross(b - a, c - a);
          float area = 0.5f * length(cr);
          if (!(area > 0.0f)) continue;
          if (!g.normals.empty()) {
            float3 ns = g.normals[t.x] + g.normals[t.y] + g.normals[t.z];
            const float4 m[3] = {make_float4(w2o[0], w2o[1], w2o[2], w2o[3]), make_float4(w2o[4], w2o[5], w2o[6], w2o[7]),
                                 make_float4(w2o[8], w2o[9], w2o[10], w2o[11])};
            ns = xform_normal(m, ns);
            if (dot(ns, cr) < 0.0f) std::swap(b, c);
          }
          L.type = ptdev::LIGHT_TRIANGLE;
          L.a = a; L.b = b; L.c = c;
          L.weight = area * lum;
        } else {
          float4 s = g.spheres[p];
          float sx = std::sqrt(in.xf[0] * in.xf[0] + in.xf[4] * in.xf[4] + in.xf[8] * in.xf[8]);
          float sy = std::sqrt(in.xf[1] * in.xf[1] + in.xf[5] * in.xf[5] + in.xf[9] * in.xf[9]);
          float sz = std::sqrt(in.xf[2] * in.xf[2] + in.xf[6] * in.xf[6] + in.xf[10] * in.xf[10]);
          float r = s.w * (sx + sy + sz) / 3.0f;
          if (!(r > 0.0f)) continue;
          L.type = ptdev::LIGHT_SPHERE;
          L.a = xf_point(in.xf, make_float3(s.x, s.y, s.z));
          L.b = make_float3(r, 0, 0);
          L.weight = 4.0f * PT_PI * r * r * lum;
        }
        lights.push_back(L);
      }
    }
    num_lights = (uint32_t)lights.size();
    double total = 0;
    std::vector<float> w(lights.size());
    for (size_t i = 0; i < lights.size(); ++i) { w[i] = lights[i].weight; total += w[i]; }
    light_total = (float)total;
    std::vector<ptdev::AliasEntry> alias;
    build_alias(w, alias);
    if (lights.empty()) { lights.resize(1); alias.resize(1); }
    d_lights.upload_vec(lights, stream);
    d_alias.upload_vec(alias, stream);
  }

  // ------------------------------------------------------------------------------------------
  static bool cam_eq(const Camera& a, const Camera& b) { return std::memcmp(&a, &b, sizeof(Camera)) == 0; }
  static bool render_settings_eq(const Settings& a, const Settings& b) {
    return a.max_depth == b.max_depth && a.rr_depth == b.rr_depth && a.clamp_indirect == b.clamp_indirect &&
           a.env_visible == b.env_visible && a.seed == b.seed && a.aovs == b.aovs;
  }
  static bool env_eq(const Environment& a, const Environment& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
  static bool sun_eq(const Sun& a, const Sun& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

  bool scene_dirty() const { return dirty_ias || dirty_geoms || dirty_materials || dirty_lights || dirty_textures || dirty_env; }

  void clear_accum() {
    size_t n = (size_t)width * height * sizeof(float4);
    CUDA_CHECK(cudaMemsetAsync(d_accum.ptr, 0, n, stream));
    CUDA_CHECK(cudaMemsetAsync(d_accum_albedo.ptr, 0, n, stream));
    CUDA_CHECK(cudaMemsetAsync(d_accum_normal.ptr, 0, n, stream));
    samples = 0;
    aov_samples = 0;
  }

  void fill_params(ptdev::LaunchParams& p) {
    p = {};
    p.handle = ias;
    p.accum = d_accum.as<float4>();
    p.accum_albedo = d_accum_albedo.as<float4>();
    p.accum_normal = d_accum_normal.as<float4>();
    p.width = width;
    p.height = height;
    p.seed = settings.seed;
    p.max_depth = (uint32_t)std::max(0, settings.max_depth);
    p.rr_depth = (uint32_t)std::max(1, settings.rr_depth);
    p.clamp_indirect = std::max(0.0f, settings.clamp_indirect);
    p.flags = (settings.ser ? ptdev::LAUNCH_SER : 0u) | (settings.env_visible ? ptdev::LAUNCH_ENV_VISIBLE : 0u) |
              (settings.aovs ? ptdev::LAUNCH_AOVS : 0u);

    // camera
    float3 pos = make_float3(cam.position[0], cam.position[1], cam.position[2]);
    float3 tgt = make_float3(cam.target[0], cam.target[1], cam.target[2]);
    float3 up = make_float3(cam.up[0], cam.up[1], cam.up[2]);
    float3 fwd = tgt - pos;
    float dist = length(fwd);
    fwd = dist > 0 ? fwd / dist : make_float3(0, 0, -1);
    float3 right = cross(fwd, up);
    if (length(right) < 1e-8f) right = cross(fwd, std::fabs(fwd.y) < 0.9f ? make_float3(0, 1, 0) : make_float3(1, 0, 0));
    right = normalize(right);
    float3 vup = cross(right, fwd);
    float th = std::tan(cam.fov_y * PT_PI / 360.0f);
    float aspect = (float)width / height;
    p.cam.pos = pos;
    p.cam.w = fwd;
    p.cam.u = right * (th * aspect);
    p.cam.v = vup * th;
    p.cam.lens_radius = std::max(0.0f, cam.aperture);
    p.cam.focus_dist = cam.focus_distance > 0 ? cam.focus_distance : std::max(dist, 1e-3f);

    p.materials = d_materials.as<const ptdev::MaterialData>();
    p.geometries = d_geoms.as<const ptdev::GeometryData>();
    p.instances = d_instances.as<const ptdev::InstanceData>();
    p.textures = d_textures.as<const cudaTextureObject_t>();
    p.lights = d_lights.as<const ptdev::LightData>();
    p.light_alias = d_alias.as<const ptdev::AliasEntry>();
    p.num_lights = num_lights;
    p.light_total_weight = light_total;
    p.ggx_albedo_lut = d_ggx_lut.as<const float>();

    // environment
    float3 ec = make_float3(env.color[0], env.color[1], env.color[2]) * env.strength;
    p.env_color = ec;
    p.has_env_tex = env_tex ? 1u : 0u;
    p.env_tex = env_tex;
    p.env_w = env_w;
    p.env_h = env_h;
    p.env_func = d_env_func.as<const float>();
    p.env_marginal_cdf = d_env_marginal.as<const float>();
    p.env_conditional_cdf = d_env_conditional.as<const float>();
    p.env_pdf_norm = env_pdf_norm;
    float rot = env.rotation / 360.0f;
    p.env_rotation = rot - std::floor(rot);

    // sun
    float3 sd = make_float3(sun.direction[0], sun.direction[1], sun.direction[2]);
    float sl = length(sd);
    p.sun_dir = sl > 0 ? sd / sl : make_float3(0, 1, 0);
    float half = std::max(0.0f, sun.angular_diameter) * 0.5f * PT_PI / 180.0f;
    p.sun_cos_max = std::cos(half);
    float3 sc = make_float3(sun.color[0], sun.color[1], sun.color[2]) * sun.intensity;
    bool sun_delta = p.sun_cos_max >= 0.9999999f;
    if (sun_delta) p.sun_cos_max = 1.0f;
    float solid = 2.0f * PT_PI * (1.0f - p.sun_cos_max);
    p.sun_radiance = sun_delta ? sc : sc / solid;
    p.sun_enabled = (sun.enabled && maxc(sc) > 0) ? 1u : 0u;

    float ws = p.sun_enabled ? 1.0f : 0.0f;
    float we = maxc(ec) > 0 ? 1.0f : 0.0f;
    float wl = num_lights > 0 && light_total > 0 ? 1.0f : 0.0f;
    float sum = ws + we + wl;
    if (sum > 0) { p.p_sun = ws / sum; p.p_env = we / sum; p.p_emit = wl / sum; }
  }

  void render(int n) {
    if (n <= 0) return;
    bool reset = force_reset || scene_dirty() || !cam_eq(cam, last_cam) || !render_settings_eq(settings, last_settings) ||
                 !env_eq(env, last_env) || !sun_eq(sun, last_sun);
    sync_scene();
    dirty_env = false;
    if (reset) {
      clear_accum();
      force_reset = false;
      last_cam = cam;
      last_settings = settings;
      last_env = env;
      last_sun = sun;
    }
    ptdev::LaunchParams p;
    fill_params(p);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    int done = 0;
    if (reset) ms_per_spp = 0.0;
    if (settings.samples_per_launch <= 0 && ms_per_spp <= 0.0 && n > 1) {
      // calibrate the auto batch size with a single-sample launch
      p.sample_offset = samples;
      p.spp = 1;
      cudaEvent_t c0, c1;
      CUDA_CHECK(cudaEventCreate(&c0));
      CUDA_CHECK(cudaEventCreate(&c1));
      CUDA_CHECK(cudaEventRecord(c0, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_params.ptr, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
      OPTIX_CHECK(optixLaunch(pipeline, stream, d_params.dptr(), sizeof(p), &sbt, width, height, 1));
      CUDA_CHECK(cudaEventRecord(c1, stream));
      CUDA_CHECK(cudaEventSynchronize(c1));
      float cms = 0;
      cudaEventElapsedTime(&cms, c0, c1);
      cudaEventDestroy(c0);
      cudaEventDestroy(c1);
      ms_per_spp = std::max(1e-3, (double)cms);
      samples += 1;
      if (settings.aovs) aov_samples += 1;
      done = 1;
    }
    int per = settings.samples_per_launch > 0
                  ? settings.samples_per_launch
                  : (ms_per_spp > 0.0 ? std::clamp((int)(kAutoLaunchMs / ms_per_spp), 1, 256) : 1);
    while (done < n) {
      int k = std::min(per, n - done);
      p.sample_offset = samples;
      p.spp = (uint32_t)k;
      CUDA_CHECK(cudaMemcpyAsync(d_params.ptr, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
      OPTIX_CHECK(optixLaunch(pipeline, stream, d_params.dptr(), sizeof(p), &sbt, width, height, 1));
      samples += k;
      if (settings.aovs) aov_samples += k;
      done += k;
    }
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    CUDA_CHECK(cudaGetLastError());
    last_ms = ms;
    last_sps = ms > 0 ? (double)width * height * n / (ms * 1e-3) : 0.0;
    double est = ms / n;
    ms_per_spp = ms_per_spp > 0.0 ? 0.7 * ms_per_spp + 0.3 * est : est;
  }

  // ------------------------------------------------------------------------------------------
  void ensure_denoiser() {
    if (!denoiser) {
      OptixDenoiserOptions o = {};
      o.guideAlbedo = 1;
      o.guideNormal = 1;
      o.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
      OPTIX_CHECK(optixDenoiserCreate(ctx, OPTIX_DENOISER_MODEL_KIND_AOV, &o, &denoiser));
    }
    if (den_w != width || den_h != height) {
      OptixDenoiserSizes s;
      OPTIX_CHECK(optixDenoiserComputeMemoryResources(denoiser, width, height, &s));
      d_den_state.alloc(s.stateSizeInBytes);
      d_den_scratch.alloc(std::max(s.withoutOverlapScratchSizeInBytes, s.computeIntensitySizeInBytes));
      d_den_intensity.alloc(sizeof(float));
      OPTIX_CHECK(optixDenoiserSetup(denoiser, stream, width, height, d_den_state.dptr(), d_den_state.size,
                                     d_den_scratch.dptr(), d_den_scratch.size));
      den_w = width;
      den_h = height;
    }
  }

  OptixImage2D image(const DeviceBuffer& b) const {
    OptixImage2D im = {};
    im.data = b.dptr();
    im.width = width;
    im.height = height;
    im.rowStrideInBytes = width * sizeof(float4);
    im.pixelStrideInBytes = sizeof(float4);
    im.format = OPTIX_PIXEL_FORMAT_FLOAT4;
    return im;
  }

  // Resolve accumulation into d_hdr (and d_denoised when denoising). Returns final HDR buffer.
  const DeviceBuffer& resolve_color() {
    int n = width * height;
    float inv = samples > 0 ? 1.0f / samples : 0.0f;
    ptk::resolve(d_accum.as<float4>(), d_hdr.as<float4>(), n, inv, stream);
    if (!settings.denoise || samples == 0 || aov_samples != samples) return d_hdr;
    ptk::resolve(d_accum_albedo.as<float4>(), d_albedo.as<float4>(), n, inv, stream);
    ptk::resolve_normal(d_accum_normal.as<float4>(), d_normal.as<float4>(), n, stream);
    ensure_denoiser();
    OptixImage2D in = image(d_hdr);
    OPTIX_CHECK(optixDenoiserComputeIntensity(denoiser, stream, &in, d_den_intensity.dptr(), d_den_scratch.dptr(),
                                              d_den_scratch.size));
    OptixDenoiserParams dp = {};
    dp.hdrIntensity = d_den_intensity.dptr();
    dp.blendFactor = 0.0f;
    OptixDenoiserGuideLayer guide = {};
    guide.albedo = image(d_albedo);
    guide.normal = image(d_normal);
    OptixDenoiserLayer layer = {};
    layer.input = in;
    layer.output = image(d_denoised);
    OPTIX_CHECK(optixDenoiserInvoke(denoiser, stream, &dp, d_den_state.dptr(), d_den_state.size, &guide, &layer, 1, 0, 0,
                                    d_den_scratch.dptr(), d_den_scratch.size));
    return d_denoised;
  }

  void tonemap_to_ldr() {
    const DeviceBuffer& hdr = resolve_color();
    ptk::tonemap(hdr.as<float4>(), d_ldr.as<uchar4>(), width * height, std::exp2(settings.exposure),
                 (int)settings.tonemap, settings.srgb ? 1 : 0, stream);
  }
};

// ================================================================================================
Renderer::Renderer(int w, int h, int device) : d(new Impl) {
  try {
    d->init(w, h, device);
  } catch (...) {
    d->destroy();
    throw;
  }
}
Renderer::~Renderer() {
  if (d) {
    cudaStreamSynchronize(d->stream);
    d->destroy();
  }
}

void Renderer::resize(int w, int h) { d->resize(w, h); }
int Renderer::width() const { return d->width; }
int Renderer::height() const { return d->height; }

uint32_t Renderer::add_material(const Material& m) {
  d->materials.push_back(m);
  d->dirty_materials = d->dirty_lights = true;
  return (uint32_t)d->materials.size() - 1;
}
void Renderer::set_material(uint32_t id, const Material& m) {
  d->check_material(id);
  const Material& old = d->materials[id];
  bool emission_changed = std::memcmp(old.emission, m.emission, sizeof(m.emission)) != 0 ||
                          old.emission_strength != m.emission_strength;
  d->materials[id] = m;
  d->dirty_materials = true;
  if (emission_changed) d->dirty_lights = true;
}
Material Renderer::get_material(uint32_t id) const {
  d->check_material(id);
  return d->materials[id];
}
uint32_t Renderer::num_materials() const { return (uint32_t)d->materials.size(); }

uint32_t Renderer::add_texture(const void* data, int w, int h, int c, bool is_float, bool srgb) {
  return d->add_texture(data, w, h, c, is_float, srgb);
}
void Renderer::remove_texture(uint32_t id) {
  if (id >= d->textures.size() || !d->textures[id].alive) throw std::out_of_range("invalid texture id");
  CUDA_CHECK(cudaStreamSynchronize(d->stream));
  d->free_texture(d->textures[id]);
  d->dirty_textures = d->dirty_materials = true;
}

uint32_t Renderer::add_mesh(const float* p, size_t nv, const uint32_t* idx, size_t nt, const float* n, const float* uv,
                            const uint32_t* pm) {
  return d->add_mesh(p, nv, idx, nt, n, uv, pm);
}
uint32_t Renderer::add_spheres(const float* s, size_t n, const uint32_t* pm) { return d->add_spheres(s, n, pm); }
void Renderer::remove_geometry(uint32_t id) {
  CUDA_CHECK(cudaStreamSynchronize(d->stream));
  d->remove_geometry(id);
}

uint32_t Renderer::add_instance(uint32_t g, uint32_t m, const float* xf) { return d->add_instance(g, m, xf); }
void Renderer::set_instance_transform(uint32_t id, const float* xf) {
  std::memcpy(d->inst(id).xf, xf, sizeof(float) * 12);
  d->dirty_ias = d->dirty_lights = true;
}
void Renderer::set_instance_material(uint32_t id, uint32_t m) {
  d->check_material(m);
  d->inst(id).material = m;
  d->dirty_ias = d->dirty_lights = true;
}
void Renderer::set_instance_visible(uint32_t id, bool v) {
  d->inst(id).visible = v;
  d->dirty_ias = d->dirty_lights = true;
}
void Renderer::remove_instance(uint32_t id) { d->remove_instance(id); }
bool Renderer::instance_alive(uint32_t id) const { return id < d->insts.size() && d->insts[id].alive; }
void Renderer::clear_scene() {
  CUDA_CHECK(cudaStreamSynchronize(d->stream));
  d->insts.clear();
  d->free_insts.clear();
  d->geoms.clear();
  d->free_geoms.clear();
  d->dirty_ias = d->dirty_geoms = d->dirty_lights = true;
}

void Renderer::set_environment_map(const float* data, int w, int h, int c) {
  CUDA_CHECK(cudaStreamSynchronize(d->stream));
  d->set_env_map(data, w, h, c);
}
void Renderer::clear_environment_map() {
  CUDA_CHECK(cudaStreamSynchronize(d->stream));
  d->free_env_tex();
  d->env_w = d->env_h = 0;
  d->dirty_env = true;
}
Environment& Renderer::environment() { return d->env; }
Sun& Renderer::sun() { return d->sun; }
Camera& Renderer::camera() { return d->cam; }
Settings& Renderer::settings() { return d->settings; }

void Renderer::render(int n) { d->render(n); }
void Renderer::reset() { d->force_reset = true; }
uint32_t Renderer::sample_count() const { return d->samples; }
Stats Renderer::stats() const {
  Stats s;
  s.samples = d->samples;
  s.last_render_ms = d->last_ms;
  s.last_samples_per_second = d->last_sps;
  for (auto& i : d->insts) s.num_instances += i.alive ? 1 : 0;
  s.num_emissive_prims = d->num_lights;
  s.gpu_memory_bytes = DeviceBuffer::total();
  return s;
}

void Renderer::read_color(float* rgba) const {
  const DeviceBuffer& b = d->resolve_color();
  CUDA_CHECK(cudaMemcpyAsync(rgba, b.ptr, (size_t)d->width * d->height * sizeof(float4), cudaMemcpyDeviceToHost, d->stream));
  CUDA_CHECK(cudaStreamSynchronize(d->stream));
}
void Renderer::read_ldr(uint8_t* rgba) const {
  d->tonemap_to_ldr();
  CUDA_CHECK(cudaMemcpyAsync(rgba, d->d_ldr.ptr, (size_t)d->width * d->height * 4, cudaMemcpyDeviceToHost, d->stream));
  CUDA_CHECK(cudaStreamSynchronize(d->stream));
}
void Renderer::read_aov(Output which, float* rgba) const {
  int n = d->width * d->height;
  float inv = d->aov_samples > 0 ? 1.0f / d->aov_samples : 0.0f;
  if (which == Output::Color) { read_color(rgba); return; }
  if (which == Output::Albedo) ptk::resolve(d->d_accum_albedo.as<float4>(), d->d_albedo.as<float4>(), n, inv, d->stream);
  else ptk::resolve_normal(d->d_accum_normal.as<float4>(), d->d_normal.as<float4>(), n, d->stream);
  const DeviceBuffer& b = which == Output::Albedo ? d->d_albedo : d->d_normal;
  CUDA_CHECK(cudaMemcpyAsync(rgba, b.ptr, (size_t)n * sizeof(float4), cudaMemcpyDeviceToHost, d->stream));
  CUDA_CHECK(cudaStreamSynchronize(d->stream));
}
const void* Renderer::update_display_device() {
  d->tonemap_to_ldr();
  return d->d_ldr.ptr;
}
void* Renderer::cuda_stream() const { return d->stream; }

}  // namespace pt
