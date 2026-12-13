// OptiX megakernel path tracer. All shading happens in raygen; rays are traced with
// optixTraverse (no closest-hit invocation) and threads are re-sorted with Shader Execution
// Reordering (optixReorder) before shading to reduce divergence on Ada GPUs.
#include <optix.h>

#include "../shared.h"
#include "bsdf.h"

using namespace ptdev;

extern "C" {
__constant__ LaunchParams params;
}

static __forceinline__ __device__ float4 tex_rgba(uint32_t id, float2 uv) {
  return tex2D<float4>(params.textures[id], uv.x, 1.0f - uv.y);
}

struct Hit {
  float3 p, ng, ns;
  float2 uv;
  float3 dpdu;  // world tangent (for normal mapping)
  uint32_t material;
  uint32_t inst;
  uint32_t prim;
  bool front;     // ray hit the outside (w.r.t. geometric/shading orientation)
  bool sphere;
};

static __forceinline__ __device__ void fetch_hit(float3 ro, float3 rd, float t, uint32_t inst_id, uint32_t prim,
                                                 float2 bary, Hit& h) {
  const InstanceData& in = params.instances[inst_id];
  const GeometryData& g = params.geometries[in.geometry];
  h.inst = inst_id;
  h.prim = prim;
  h.material = g.prim_materials ? g.prim_materials[prim] : in.material;
  if (g.type == GEOM_TRIANGLES) {
    h.sphere = false;
    uint3 tri = g.indices[prim];
    float3 p0 = xform_point(in.o2w, g.positions[tri.x]);
    float3 p1 = xform_point(in.o2w, g.positions[tri.y]);
    float3 p2 = xform_point(in.o2w, g.positions[tri.z]);
    float b1 = bary.x, b2 = bary.y, b0 = 1.0f - b1 - b2;
    h.p = p0 * b0 + p1 * b1 + p2 * b2;
    float3 e1 = p1 - p0, e2 = p2 - p0;
    h.ng = normalize(cross(e1, e2));
    if (g.normals) {
      float3 n = g.normals[tri.x] * b0 + g.normals[tri.y] * b1 + g.normals[tri.z] * b2;
      n = xform_normal(in.w2o, n);
      float l2 = dot(n, n);
      h.ns = l2 > 0.0f ? n * rsqrtf(l2) : h.ng;
      if (dot(h.ns, h.ng) < 0.0f) h.ng = -h.ng;  // trust supplied normals for orientation
    } else {
      h.ns = h.ng;
    }
    if (g.uvs) {
      float2 t0 = g.uvs[tri.x], t1 = g.uvs[tri.y], t2 = g.uvs[tri.z];
      h.uv = t0 * b0 + t1 * b1 + t2 * b2;
      float2 d1 = t1 - t0, d2 = t2 - t0;
      float det = d1.x * d2.y - d1.y * d2.x;
      h.dpdu = fabsf(det) > 1e-20f ? (e1 * d2.y - e2 * d1.y) / det : e1;
    } else {
      h.uv = make_float2(b1, b2);
      h.dpdu = e1;
    }
  } else {
    h.sphere = true;
    float4 s = g.spheres[prim];
    float3 c = make_float3(s.x, s.y, s.z);
    float3 pw = ro + rd * t;
    float3 po = xform_point(in.w2o, pw);
    float3 no = normalize(po - c);
    h.p = xform_point(in.o2w, c + no * s.w);  // re-project onto the surface for precision
    h.ng = h.ns = normalize(xform_normal(in.w2o, no));
    float phi = atan2f(no.x, -no.z);
    h.uv = make_float2(0.5f + phi * PT_INV_2PI, 1.0f - acosf(clampf(no.y, -1.0f, 1.0f)) * PT_INV_PI);
    h.dpdu = xform_vector(in.o2w, make_float3(-no.z, 0.0f, no.x));
  }
  h.front = dot(rd, h.ng) < 0.0f;
}

struct ShadeMat {
  BsdfInputs bi;
  float3 emission;
  uint32_t flags;
  float3 sigma_a;  // interior absorption
  bool has_medium;
};

static __forceinline__ __device__ void eval_material(const MaterialData& m, Hit& h, ShadeMat& s) {
  s.bi.base = m.base_color;
  s.bi.metallic = m.metallic;
  s.bi.roughness = m.roughness;
  s.bi.ior = m.ior;
  s.bi.transmission = m.transmission;
  s.bi.specular = m.specular;
  s.bi.clearcoat = m.clearcoat;
  s.bi.cc_roughness = m.clearcoat_roughness;
  s.bi.thin = (m.flags & MAT_THIN_WALLED) != 0;
  s.flags = m.flags;
  s.emission = m.emission;
  if (m.base_color_tex != NO_TEX) s.bi.base = s.bi.base * make3(tex_rgba(m.base_color_tex, h.uv));
  if (m.metallic_roughness_tex != NO_TEX) {
    float4 mr = tex_rgba(m.metallic_roughness_tex, h.uv);
    s.bi.roughness *= mr.y;
    s.bi.metallic *= mr.z;
  }
  if (m.emission_tex != NO_TEX && m.emission_lum > 0.0f) s.emission = s.emission * make3(tex_rgba(m.emission_tex, h.uv));
  if (m.normal_tex != NO_TEX) {
    float4 t = tex_rgba(m.normal_tex, h.uv);
    float3 tn = make_float3((t.x * 2.0f - 1.0f) * m.normal_strength, (t.y * 2.0f - 1.0f) * m.normal_strength,
                            t.z * 2.0f - 1.0f);
    float3 T = h.dpdu - h.ns * dot(h.ns, h.dpdu);
    float tl = dot(T, T);
    if (tl > 1e-20f) {
      T = T * rsqrtf(tl);
      float3 B = cross(h.ns, T);
      float3 n = normalize(T * tn.x + B * tn.y + h.ns * tn.z);
      if (dot(n, h.ng) * dot(h.ns, h.ng) > 0.0f) h.ns = n;
    }
  }
  s.has_medium = m.transmission > 0.0f && m.attenuation_distance > 0.0f && !s.bi.thin;
  if (s.has_medium) {
    float3 c = m.attenuation_color;
    float inv = 1.0f / m.attenuation_distance;
    s.sigma_a = make_float3(-logf(fmaxf(c.x, 1e-6f)) * inv, -logf(fmaxf(c.y, 1e-6f)) * inv,
                            -logf(fmaxf(c.z, 1e-6f)) * inv);
  }
}

static __forceinline__ __device__ float ggx_albedo(float roughness, float mu) {
  if (roughness * roughness < DELTA_ALPHA || !params.ggx_albedo_lut) return 1.0f;
  const int N = GGX_LUT_SIZE;
  float x = saturate(mu) * (N - 1), y = saturate(roughness) * (N - 1);
  int x0 = min((int)x, N - 2), y0 = min((int)y, N - 2);
  float fx = x - x0, fy = y - y0;
  const float* L = params.ggx_albedo_lut;
  float a = L[y0 * N + x0] * (1 - fx) + L[y0 * N + x0 + 1] * fx;
  float b = L[(y0 + 1) * N + x0] * (1 - fx) + L[(y0 + 1) * N + x0 + 1] * fx;
  return a * (1 - fy) + b * fy;
}

// ---------------------------------------------------------------------------------------------
// Environment
static __forceinline__ __device__ float2 dir_to_equirect(float3 d) {
  float u = 0.5f + atan2f(d.x, -d.z) * PT_INV_2PI - params.env_rotation;
  u -= floorf(u);
  float v = acosf(clampf(d.y, -1.0f, 1.0f)) * PT_INV_PI;
  return make_float2(u, v);
}

static __forceinline__ __device__ float3 env_radiance(float3 d) {
  if (!params.has_env_tex) return params.env_color;
  float2 uv = dir_to_equirect(d);
  return make3(tex2D<float4>(params.env_tex, uv.x, uv.y)) * params.env_color;
}

static __forceinline__ __device__ float env_pdf(float3 d) {
  if (!params.has_env_tex) return PT_INV_4PI;
  float2 uv = dir_to_equirect(d);
  uint32_t x = min((uint32_t)(uv.x * params.env_w), params.env_w - 1);
  uint32_t y = min((uint32_t)(uv.y * params.env_h), params.env_h - 1);
  float sin_t = sqrtf(fmaxf(0.0f, 1.0f - d.y * d.y));
  if (sin_t <= 0.0f) return 0.0f;
  float pdf_uv = params.env_func[y * params.env_w + x] * params.env_pdf_norm;
  return pdf_uv / (2.0f * PT_PI * PT_PI * sin_t);
}

static __forceinline__ __device__ uint32_t upper_bound_cdf(const float* cdf, uint32_t n, float u) {
  // cdf has n+1 entries, cdf[0]=0, cdf[n]=1; returns i with cdf[i] <= u < cdf[i+1]
  uint32_t lo = 0, hi = n;
  while (lo + 1 < hi) {
    uint32_t mid = (lo + hi) >> 1;
    if (cdf[mid] <= u) lo = mid; else hi = mid;
  }
  return lo;
}

static __forceinline__ __device__ float3 env_sample(float2 u, float& pdf) {
  if (!params.has_env_tex) {
    pdf = PT_INV_4PI;
    return sample_uniform_sphere(u);
  }
  uint32_t W = params.env_w, H = params.env_h;
  uint32_t y = upper_bound_cdf(params.env_marginal_cdf, H, u.y);
  float c0 = params.env_marginal_cdf[y], c1 = params.env_marginal_cdf[y + 1];
  float fy = (u.y - c0) / fmaxf(c1 - c0, 1e-12f);
  const float* row = params.env_conditional_cdf + (size_t)y * (W + 1);
  uint32_t x = upper_bound_cdf(row, W, u.x);
  float r0 = row[x], r1 = row[x + 1];
  float fx = (u.x - r0) / fmaxf(r1 - r0, 1e-12f);
  float uu = (x + saturate(fx)) / W;
  float vv = (y + saturate(fy)) / H;
  float theta = vv * PT_PI;
  float phi = (uu + params.env_rotation - 0.5f) * 2.0f * PT_PI;
  float st, ct, sp, cp;
  __sincosf(theta, &st, &ct);
  __sincosf(phi, &sp, &cp);
  float3 d = make_float3(st * sp, ct, -st * cp);
  if (st <= 0.0f) { pdf = 0.0f; return d; }
  pdf = params.env_func[y * W + x] * params.env_pdf_norm / (2.0f * PT_PI * PT_PI * st);
  return d;
}

static __forceinline__ __device__ float sun_pdf_solid() {
  return 1.0f / (2.0f * PT_PI * (1.0f - params.sun_cos_max));
}
static __forceinline__ __device__ bool sun_is_delta() { return params.sun_cos_max >= 0.9999999f; }

// ---------------------------------------------------------------------------------------------
// Emissive geometry
static __forceinline__ __device__ float sphere_cone_pdf(float3 p, float3 c, float r) {
  float d2 = dot(c - p, c - p);
  float s2 = r * r / d2;
  if (s2 >= 1.0f) return 0.0f;  // inside: not handled by cone sampling (light pdf 0)
  float cos_max = sqrtf(1.0f - s2);
  return 1.0f / (2.0f * PT_PI * (1.0f - cos_max));
}

static __forceinline__ __device__ float3 emitted(const ShadeMat& sm, bool front) {
  return (front || (sm.flags & MAT_EMISSION_TWO_SIDED)) ? sm.emission : f3(0.0f);
}

struct LightSample {
  float3 wi;
  float dist;
  float3 Le;
  float pdf;  // solid angle, includes selection probabilities (0 => delta handled via `delta`)
  bool delta;
};

static __forceinline__ __device__ bool sample_emitter(float u_sel, float2 u, float3 p, LightSample& ls) {
  uint32_t n = params.num_lights;
  float fi = u_sel * n;
  uint32_t i = min((uint32_t)fi, n - 1);
  AliasEntry ae = params.light_alias[i];
  if (fi - i >= ae.prob) i = ae.alias;
  const LightData& L = params.lights[i];
  const MaterialData& m = params.materials[L.material];
  float sel = L.weight / params.light_total_weight;
  float3 q, nl;
  float2 uv;
  if (L.type == LIGHT_TRIANGLE) {
    float2 b = sample_triangle(u);
    float b0 = 1.0f - b.x - b.y;
    q = L.a * b0 + L.b * b.x + L.c * b.y;
    // host orients the winding so that the front (emitting) side matches the shading normals
    nl = normalize(cross(L.b - L.a, L.c - L.a));
    float3 d = q - p;
    float d2 = dot(d, d);
    ls.dist = sqrtf(d2);
    ls.wi = d / ls.dist;
    float cos_l = dot(nl, ls.wi);
    if (cos_l >= 0.0f && !(m.flags & MAT_EMISSION_TWO_SIDED)) return false;
    cos_l = fabsf(cos_l);
    if (cos_l < 1e-7f) return false;
    // pdf_area = 1/A ; selection = A*lum/total  =>  solid-angle pdf = lum*d2/(total*cos)
    ls.pdf = params.p_emit * m.emission_lum * d2 / (params.light_total_weight * cos_l);
    uv = make_float2(b.x, b.y);
    if (m.emission_tex != NO_TEX) {
      const GeometryData& g = params.geometries[params.instances[L.instance].geometry];
      if (g.uvs) {
        uint3 tri = g.indices[L.prim];
        uv = g.uvs[tri.x] * b0 + g.uvs[tri.y] * b.x + g.uvs[tri.z] * b.y;
      }
    }
  } else {
    float3 c = L.a;
    float r = L.b.x;
    float3 dc = c - p;
    float d2c = dot(dc, dc);
    float s2 = r * r / d2c;
    if (s2 >= 1.0f) return false;
    float cos_max = sqrtf(1.0f - s2);
    float dcl = sqrtf(d2c);
    Frame f = Frame::from_n(dc / dcl);
    float3 wl = sample_uniform_cone(u, cos_max);
    ls.wi = f.to_world(wl);
    // distance to sphere along wi
    float b = dot(ls.wi, dc);
    float disc = r * r - (d2c - b * b);
    ls.dist = b - sqrtf(fmaxf(disc, 0.0f));
    ls.pdf = params.p_emit * sel / (2.0f * PT_PI * (1.0f - cos_max));
    q = p + ls.wi * ls.dist;
    const InstanceData& in = params.instances[L.instance];
    float3 no = normalize(xform_point(in.w2o, q) - xform_point(in.w2o, c));
    float phi = atan2f(no.x, -no.z);
    uv = make_float2(0.5f + phi * PT_INV_2PI, 1.0f - acosf(clampf(no.y, -1.0f, 1.0f)) * PT_INV_PI);
  }
  ls.Le = m.emission;
  if (m.emission_tex != NO_TEX) ls.Le = ls.Le * make3(tex_rgba(m.emission_tex, uv));
  ls.delta = false;
  return ls.pdf > 0.0f;
}

static __forceinline__ __device__ bool occluded(float3 o, float3 d, float tmax) {
  optixTraverse(params.handle, o, d, 0.0f, tmax, 0.0f, OptixVisibilityMask(0xFF),
                OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
  return optixHitObjectIsHit();
}

static __forceinline__ __device__ float3 clamp_contrib(float3 c, uint32_t depth) {
  if (depth > 0 && params.clamp_indirect > 0.0f) {
    float m = maxc(c);
    if (m > params.clamp_indirect) c = c * (params.clamp_indirect / m);
  }
  return c;
}

// ---------------------------------------------------------------------------------------------
extern "C" __global__ void __raygen__pathtrace() {
  const uint3 idx = optixGetLaunchIndex();
  const uint32_t px = idx.x, py = idx.y;
  const uint32_t pixel = py * params.width + px;
  const bool want_aov = (params.flags & LAUNCH_AOVS) != 0;
  const bool use_ser = (params.flags & LAUNCH_SER) != 0;

  float3 sum = f3(0.0f), albedo_sum = f3(0.0f), normal_sum = f3(0.0f);
  float alpha_sum = 0.0f;

  for (uint32_t s = 0; s < params.spp; ++s) {
    Sampler smp;
    smp.init(pixel, params.sample_offset + s, params.seed);

    // ---- camera ray (box filter, thin lens) ----
    float2 jitter = smp.next2();
    float2 ulens = smp.next2();
    float sx = 2.0f * ((px + jitter.x) / params.width) - 1.0f;
    float sy = 1.0f - 2.0f * ((py + jitter.y) / params.height);
    const CameraData& cam = params.cam;
    float3 dir = normalize(cam.w + cam.u * sx + cam.v * sy);
    float3 ro = cam.pos;
    if (cam.lens_radius > 0.0f) {
      float3 focus = cam.pos + dir * (cam.focus_dist / dot(dir, cam.w));
      float2 d = sample_concentric_disk(ulens);
      ro = cam.pos + normalize(cam.u) * (d.x * cam.lens_radius) + normalize(cam.v) * (d.y * cam.lens_radius);
      dir = normalize(focus - ro);
    }
    float3 rd = dir;

    float3 L = f3(0.0f), beta = f3(1.0f);
    float alpha = 0.0f;
    bool specular = true;
    float prev_pdf = 0.0f;
    float3 prev_p = ro;
    uint32_t medium = NO_MEDIUM;
    float3 medium_sigma = f3(0.0f);
    bool aov_done = !want_aov;
    float3 aov_albedo = f3(0.0f), aov_normal = f3(0.0f);

    for (uint32_t depth = 0;; ++depth) {
      optixTraverse(params.handle, ro, rd, 0.0f, 1e16f, 0.0f, OptixVisibilityMask(0xFF),
                    OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
      if (use_ser) {
        uint32_t hint = optixHitObjectIsHit() ? params.instances[optixHitObjectGetInstanceId()].hint : 3u;
        optixReorder(hint, 2);
      }

      if (optixHitObjectIsMiss()) {
        if (medium != NO_MEDIUM) {
          // ray escaped from inside a medium (open mesh): treat as absorbed
          break;
        }
        float3 Le = (depth == 0 && !(params.flags & LAUNCH_ENV_VISIBLE)) ? f3(0.0f) : env_radiance(rd);
        float w_env = 1.0f;
        if (!specular && params.p_env > 0.0f) w_env = power_heuristic(prev_pdf, params.p_env * env_pdf(rd));
        L += clamp_contrib(beta * Le * w_env, depth);
        if (params.sun_enabled && !sun_is_delta() && dot(rd, params.sun_dir) >= params.sun_cos_max &&
            (depth > 0 || (params.flags & LAUNCH_ENV_VISIBLE))) {
          float w_sun = specular ? 1.0f : power_heuristic(prev_pdf, params.p_sun * sun_pdf_solid());
          L += clamp_contrib(beta * params.sun_radiance * w_sun, depth);
        }
        if (depth == 0) alpha = (params.flags & LAUNCH_ENV_VISIBLE) ? 1.0f : 0.0f;
        if (!aov_done) {
          aov_albedo = depth == 0 ? fmaxf3(f3(1.0f) - expf3(-Le), 0.0f) : aov_albedo;
          aov_done = true;
        }
        break;
      }

      const float t = optixHitObjectGetRayTmax();
      Hit h;
      {
        const uint32_t inst_id = optixHitObjectGetInstanceId();
        const bool is_tri = optixGetPrimitiveType(optixHitObjectGetHitKind()) == OPTIX_PRIMITIVE_TYPE_TRIANGLE;
        const float2 bary = is_tri ? optixHitObjectGetTriangleBarycentrics() : make_float2(0.0f, 0.0f);
        fetch_hit(ro, rd, t, inst_id, optixHitObjectGetPrimitiveIndex(), bary, h);
      }
      if (depth == 0) alpha = 1.0f;

      if (medium != NO_MEDIUM) beta *= expf3(-medium_sigma * t);

      const MaterialData& md = params.materials[h.material];
      ShadeMat sm;
      eval_material(md, h, sm);

      // ---- emission ----
      if (md.emission_lum > 0.0f) {
        float3 Le = emitted(sm, h.front);
        if (!is_black(Le)) {
          float w = 1.0f;
          if (!specular) {
            float light_pdf;
            if (h.sphere) {
              const InstanceData& in = params.instances[h.inst];
              const GeometryData& g = params.geometries[in.geometry];
              float4 sp = g.spheres[h.prim];
              float3 c = xform_point(in.o2w, make_float3(sp.x, sp.y, sp.z));
              float r = sp.w * in.uniform_scale;
              float sel = 4.0f * PT_PI * r * r * md.emission_lum / params.light_total_weight;
              light_pdf = params.p_emit * sel * sphere_cone_pdf(prev_p, c, r);
            } else {
              float cos_l = fabsf(dot(h.ng, rd));
              light_pdf = cos_l > 0.0f ? params.p_emit * md.emission_lum * t * t / (params.light_total_weight * cos_l) : 0.0f;
            }
            w = power_heuristic(prev_pdf, light_pdf);
          }
          L += clamp_contrib(beta * Le * w, depth);
        }
      }

      if (depth >= params.max_depth) break;

      // ---- orient & set up BSDF ----
      const bool transmissive = sm.bi.transmission > 0.0f && !sm.bi.thin;
      float3 wo_w = -rd;
      if (!transmissive && !h.front) { h.ng = -h.ng; h.ns = -h.ns; }
      if (!transmissive && dot(wo_w, h.ns) <= 0.0f) h.ns = h.ng;  // shading-normal fix
      Frame frame = Frame::from_n(h.ns);
      float3 wo_raw = frame.to_local(wo_w);
      float3 wo = wo_raw;
      Bsdf bsdf;
      bsdf.setup(sm.bi, wo, ggx_albedo(sm.bi.roughness, fabsf(wo_raw.z)));

      if (!aov_done) {
        aov_albedo = sm.bi.base;
        aov_normal = h.ns;
        if (!bsdf.all_delta()) aov_done = true;
      }

      // ---- next event estimation ----
      if (!bsdf.all_delta()) {
        float u_sel = smp.next1();
        float2 ul = smp.next2();
        LightSample ls;
        bool ok = false;
        if (u_sel < params.p_sun) {
          if (sun_is_delta()) {
            ls.wi = params.sun_dir;
            ls.pdf = params.p_sun;
            ls.delta = true;
            ls.Le = params.sun_radiance;  // already irradiance for a delta sun
          } else {
            Frame sf = Frame::from_n(params.sun_dir);
            ls.wi = sf.to_world(sample_uniform_cone(ul, params.sun_cos_max));
            ls.pdf = params.p_sun * sun_pdf_solid();
            ls.delta = false;
            ls.Le = params.sun_radiance;
          }
          ls.dist = 1e16f;
          ok = true;
        } else if (u_sel < params.p_sun + params.p_env) {
          float pdf;
          ls.wi = env_sample(ul, pdf);
          ls.pdf = params.p_env * pdf;
          ls.Le = env_radiance(ls.wi);
          ls.dist = 1e16f;
          ls.delta = false;
          ok = pdf > 0.0f;
        } else if (params.p_emit > 0.0f) {
          float u2 = (u_sel - params.p_sun - params.p_env) / params.p_emit;
          ok = sample_emitter(fminf(u2, 0.99999994f), ul, h.p, ls);
        }
        if (ok && !is_black(ls.Le)) {
          float cos_ng = dot(ls.wi, h.ng), cos_ns = dot(ls.wi, h.ns);
          if (cos_ng * cos_ns > 0.0f) {
            float bpdf;
            float3 f = bsdf.eval(wo_raw, frame.to_local(ls.wi), bpdf);
            if (!is_black(f)) {
              float3 o = offset_ray(h.p, cos_ng > 0.0f ? h.ng : -h.ng);
              float tmax = ls.dist < 1e15f ? ls.dist * (1.0f - 1e-4f) : 1e16f;
              if (!occluded(o, ls.wi, tmax)) {
                float w = ls.delta ? 1.0f : power_heuristic(ls.pdf, bpdf);
                L += clamp_contrib(beta * f * ls.Le * (fabsf(cos_ns) * w / ls.pdf), depth + 1);
              }
            }
          }
        }
      }

      // ---- BSDF sampling ----
      float uc = smp.next1();
      float2 ub = smp.next2();
      BsdfSample bs;
      if (!bsdf_sample(bsdf, wo, uc, ub, bs)) break;
      float3 wi = frame.to_world(bs.wi);
      float cng = dot(wi, h.ng);
      bool trans_event = bs.wi.z * wo_raw.z < 0.0f;
      if (!trans_event && cng * dot(wo_w, h.ng) <= 0.0f) break;  // reflection leaked through geometry
      if (trans_event && cng * dot(wo_w, h.ng) >= 0.0f) break;
      beta *= bs.weight;
      specular = bs.delta;
      prev_pdf = bs.pdf;
      prev_p = h.p;
      if (trans_event && transmissive) {
        if (wo_raw.z > 0.0f) {  // entering
          medium = sm.has_medium ? h.material : NO_MEDIUM;
          medium_sigma = sm.has_medium ? sm.sigma_a : f3(0.0f);
        } else {
          medium = NO_MEDIUM;
        }
      }
      ro = offset_ray(h.p, cng > 0.0f ? h.ng : -h.ng);
      rd = wi;

      // ---- Russian roulette ----
      if (depth + 1 >= params.rr_depth) {
        float q = fminf(maxc(beta), 0.95f);
        if (smp.next1() >= q) break;
        beta *= 1.0f / q;
      }
      if (!(maxc(beta) > 0.0f) || !isfinite(maxc(beta))) break;
    }

    if (!(isfinite(L.x) && isfinite(L.y) && isfinite(L.z))) L = f3(0.0f);
    sum += L;
    alpha_sum += alpha;
    albedo_sum += aov_albedo;
    normal_sum += aov_normal;
  }

  float4 a = params.accum[pixel];
  params.accum[pixel] = make_float4(a.x + sum.x, a.y + sum.y, a.z + sum.z, a.w + alpha_sum);
  if (want_aov) {
    float4 b = params.accum_albedo[pixel];
    params.accum_albedo[pixel] = make_float4(b.x + albedo_sum.x, b.y + albedo_sum.y, b.z + albedo_sum.z, 1.0f);
    float4 n = params.accum_normal[pixel];
    params.accum_normal[pixel] = make_float4(n.x + normal_sum.x, n.y + normal_sum.y, n.z + normal_sum.z, 1.0f);
  }
}

// Two-sided analytic sphere intersection (the built-in sphere primitive does not report hits
// for rays starting inside, which refraction needs). Precision per Ray Tracing Gems ch. 7.
extern "C" __global__ void __intersection__sphere() {
  const InstanceData& in = params.instances[optixGetInstanceId()];
  const float4 s = params.geometries[in.geometry].spheres[optixGetPrimitiveIndex()];
  const float3 O = optixGetObjectRayOrigin();
  const float3 D = optixGetObjectRayDirection();
  const float3 f = O - make_float3(s.x, s.y, s.z);
  const float a = dot(D, D);
  const float bp = -dot(f, D);
  const float3 l = f + D * (bp / a);
  const float r2 = s.w * s.w;
  const float disc = r2 - dot(l, l);
  if (disc < 0.0f) return;
  const float c = dot(f, f) - r2;
  const float q = bp + copysignf(sqrtf(a * disc), bp);
  float t0 = c / q, t1 = q / a;
  if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
  const float tmin = optixGetRayTmin(), tmax = optixGetRayTmax();
  if (t0 > tmin && t0 < tmax) optixReportIntersection(t0, 0u);
  else if (t1 > tmin && t1 < tmax) optixReportIntersection(t1, 1u);
}

extern "C" __global__ void __miss__noop() {}
extern "C" __global__ void __closesthit__noop() {}
