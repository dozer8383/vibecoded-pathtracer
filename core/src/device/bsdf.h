// Principled-style layered BSDF: Lambert diffuse + GGX specular (dielectric/metal),
// rough/smooth dielectric transmission (Walter 2007), thin-walled transmission and a GGX clearcoat.
// All directions are in the local shading frame (z = shading normal).
#pragma once
#include "sampling.h"

#define DELTA_ALPHA 1e-3f

struct BsdfInputs {
  float3 base;
  float metallic, roughness, ior, transmission, specular, clearcoat, cc_roughness;
  bool thin;
};

__device__ __forceinline__ float ggx_D(float3 m, float a2) {
  float c2 = m.z * m.z;
  float d = c2 * (a2 - 1.0f) + 1.0f;
  return a2 / (PT_PI * d * d);
}
__device__ __forceinline__ float ggx_lambda(float3 w, float a2) {
  float c2 = w.z * w.z;
  if (c2 <= 0.0f) return 1e30f;
  float t2 = fmaxf(0.0f, 1.0f - c2) / c2;
  return 0.5f * (sqrtf(1.0f + a2 * t2) - 1.0f);
}
__device__ __forceinline__ float ggx_G1(float3 w, float a2) { return 1.0f / (1.0f + ggx_lambda(w, a2)); }
__device__ __forceinline__ float ggx_G2(float3 wo, float3 wi, float a2) {
  return 1.0f / (1.0f + ggx_lambda(wo, a2) + ggx_lambda(wi, a2));
}
// pdf of visible normal m as seen from w
__device__ __forceinline__ float ggx_pdf_vis(float3 w, float3 m, float a2) {
  return ggx_G1(w, a2) / fabsf(w.z) * ggx_D(m, a2) * fabsf(dot(w, m));
}
// Dupuy & Benyoub 2023, "Sampling Visible GGX Normals with Spherical Caps". Requires w.z >= 0.
__device__ __forceinline__ float3 ggx_sample_vndf(float3 w, float alpha, float2 u) {
  float3 ws = normalize(make_float3(w.x * alpha, w.y * alpha, w.z));
  float phi = 2.0f * PT_PI * u.x;
  float z = (1.0f - u.y) * (1.0f + ws.z) - ws.z;
  float st = sqrtf(saturate(1.0f - z * z));
  float s, c;
  __sincosf(phi, &s, &c);
  float3 h = make_float3(st * c + ws.x, st * s + ws.y, z + ws.z);
  return normalize(make_float3(h.x * alpha, h.y * alpha, fmaxf(h.z, 1e-7f)));
}

__device__ __forceinline__ float fresnel_dielectric(float cos_i, float eta) {
  cos_i = clampf(cos_i, -1.0f, 1.0f);
  if (cos_i < 0.0f) { eta = 1.0f / eta; cos_i = -cos_i; }
  float sin2_t = (1.0f - cos_i * cos_i) / (eta * eta);
  if (sin2_t >= 1.0f) return 1.0f;
  float cos_t = sqrtf(fmaxf(0.0f, 1.0f - sin2_t));
  float rpa = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
  float rpe = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
  return 0.5f * (rpa * rpa + rpe * rpe);
}
__device__ __forceinline__ float schlick_w(float c) {
  float m = saturate(1.0f - c), m2 = m * m;
  return m2 * m2 * m;
}
__device__ __forceinline__ float3 schlick(float3 f0, float c) { return f0 + (f3(1.0f) - f0) * schlick_w(c); }

__device__ __forceinline__ bool refract_dir(float3 wi, float3 n, float eta, float& etap, float3& wt) {
  float cos_i = dot(n, wi);
  if (cos_i < 0.0f) { eta = 1.0f / eta; cos_i = -cos_i; n = -n; }
  float sin2_t = fmaxf(0.0f, 1.0f - cos_i * cos_i) / (eta * eta);
  if (sin2_t >= 1.0f) return false;
  float cos_t = sqrtf(1.0f - sin2_t);
  wt = -wi / eta + (cos_i / eta - cos_t) * n;
  etap = eta;
  return true;
}
__device__ __forceinline__ float3 reflect_dir(float3 wo, float3 m) { return 2.0f * dot(wo, m) * m - wo; }

struct Bsdf {
  BsdfInputs in;
  float alpha, a2, cc_alpha, cc_a2;
  bool spec_delta, cc_delta;
  bool flipped;   // thin-walled seen from the back: frame z flipped
  bool interior;  // inside a refractive object: pure dielectric
  float base_scale;
  float3 ms_comp;  // multiple-scattering compensation for the specular lobe (Turquin 2019)
  float w_diff, w_spec, w_glass, w_cc;  // lobe weights (diffuse/spec/glass in energy units)
  float p_diff, p_spec, p_glass, p_cc;  // lobe sampling probabilities

  __device__ float3 F_spec(float c) const {
    float3 metal = schlick(in.base, c);
    float diel = in.specular * fresnel_dielectric(c, in.ior);
    return (metal * in.metallic + f3(diel * (1.0f - in.metallic) * (1.0f - in.transmission))) * ms_comp;
  }

  __device__ bool all_delta() const {
    return p_diff == 0.0f && (p_spec == 0.0f || spec_delta) && (p_glass == 0.0f || spec_delta) &&
           (p_cc == 0.0f || cc_delta);
  }

  // E_spec: GGX directional albedo for (roughness, |wo.z|), 1 for delta lobes
  __device__ void setup(const BsdfInputs& bi, float3& wo, float E_spec) {
    in = bi;
    {
      float f0d = sqr((bi.ior - 1.0f) / (bi.ior + 1.0f)) * bi.specular;
      float3 F0 = bi.base * bi.metallic + f3(f0d * (1.0f - bi.metallic) * (1.0f - bi.transmission));
      float k = (1.0f - E_spec) / fmaxf(E_spec, 1e-3f);
      ms_comp = f3(1.0f) + F0 * k;
    }
    alpha = in.roughness * in.roughness;
    spec_delta = alpha < DELTA_ALPHA;
    alpha = fmaxf(alpha, DELTA_ALPHA);
    a2 = alpha * alpha;
    cc_alpha = in.cc_roughness * in.cc_roughness;
    cc_delta = cc_alpha < DELTA_ALPHA;
    cc_alpha = fmaxf(cc_alpha, DELTA_ALPHA);
    cc_a2 = cc_alpha * cc_alpha;
    flipped = false;
    interior = false;
    if (wo.z < 0.0f) {
      if (in.thin || in.transmission <= 0.0f) { flipped = true; wo.z = -wo.z; }
      else interior = true;
    }
    if (interior) {
      base_scale = 1.0f;
      w_diff = w_spec = w_cc = 0.0f;
      w_glass = 1.0f;
      p_diff = p_spec = p_cc = 0.0f;
      p_glass = 1.0f;
      return;
    }
    float co = fmaxf(wo.z, 1e-6f);
    float fcc = in.clearcoat > 0.0f ? in.clearcoat * (0.04f + 0.96f * schlick_w(co)) : 0.0f;
    base_scale = 1.0f - fcc;
    float dielectric = (1.0f - in.metallic) * (1.0f - in.transmission);
    w_diff = base_scale * dielectric * (1.0f - in.specular * fresnel_dielectric(co, in.ior));
    w_glass = base_scale * (1.0f - in.metallic) * in.transmission;
    w_cc = in.clearcoat;
    float pd = w_diff * luminance(in.base);
    float ps = base_scale * luminance(F_spec(co));
    float pg = w_glass;
    float pc = fcc;
    float sum = pd + ps + pg + pc;
    if (sum <= 0.0f) { p_diff = p_spec = p_glass = p_cc = 0.0f; return; }
    float inv = 1.0f / sum;
    p_diff = pd * inv; p_spec = ps * inv; p_glass = pg * inv; p_cc = pc * inv;
  }

  // ---- dielectric (glass) lobe, rough --------------------------------------------------------
  __device__ float3 glass_eval(float3 wo, float3 wi, float& pdf) const {
    pdf = 0.0f;
    float co = wo.z, ci = wi.z;
    if (co == 0.0f || ci == 0.0f) return f3(0.0f);
    if (in.thin) {
      // thin sheet: reflection + mirrored "pass-through" lobe sharing one microfacet distribution
      bool trans = ci < 0.0f;
      float3 wr = trans ? make_float3(wi.x, wi.y, -wi.z) : wi;
      float3 m = normalize(wo + wr);
      float F = fresnel_dielectric(dot(wo, m), in.ior);
      float D = ggx_D(m, a2), G = ggx_G2(wo, wr, a2);
      float base_pdf = ggx_pdf_vis(wo, m, a2) / (4.0f * fabsf(dot(wo, m)));
      float k = trans ? 1.0f - F : F;
      pdf = base_pdf * k;
      float f = D * G * k / (4.0f * fabsf(co * wr.z));
      return trans ? in.base * f : f3(f);
    }
    bool reflect = co * ci > 0.0f;
    float eta = in.ior;
    float etap = reflect ? 1.0f : (co > 0.0f ? eta : 1.0f / eta);
    float3 wm = wi * etap + wo;
    if (dot(wm, wm) == 0.0f) return f3(0.0f);
    wm = normalize(wm);
    if (wm.z < 0.0f) wm = -wm;
    if (dot(wm, wi) * ci < 0.0f || dot(wm, wo) * co < 0.0f) return f3(0.0f);
    float F = fresnel_dielectric(dot(wo, wm), eta);
    float D = ggx_D(wm, a2);
    float G = ggx_G2(wo, wi, a2);
    float pdf_m = ggx_pdf_vis(wo, wm, a2);
    if (reflect) {
      pdf = pdf_m / (4.0f * fabsf(dot(wo, wm))) * F;
      return f3(D * G * F / fabsf(4.0f * ci * co));
    }
    float denom = sqr(dot(wi, wm) + dot(wo, wm) / etap);
    pdf = pdf_m * fabsf(dot(wi, wm)) / denom * (1.0f - F);
    float ft = D * (1.0f - F) * G * fabsf(dot(wi, wm) * dot(wo, wm) / (ci * co * denom)) / (etap * etap);
    return (co > 0.0f ? in.base : f3(1.0f)) * ft;
  }

  // Sum of all non-delta lobes and their combined pdf. wo/wi in (possibly flipped) local frame.
  __device__ float3 eval_local(float3 wo, float3 wi, float& pdf) const {
    pdf = 0.0f;
    float3 f = f3(0.0f);
    if (!interior && wi.z > 0.0f) {
      if (p_diff > 0.0f) {
        f += in.base * (w_diff * PT_INV_PI);
        pdf += p_diff * wi.z * PT_INV_PI;
      }
      float3 m = normalize(wo + wi);
      float dom = fmaxf(dot(wo, m), 1e-7f);
      if (p_spec > 0.0f && !spec_delta) {
        float D = ggx_D(m, a2), G = ggx_G2(wo, wi, a2);
        f += F_spec(dom) * (base_scale * D * G / (4.0f * wo.z * wi.z));
        pdf += p_spec * ggx_pdf_vis(wo, m, a2) / (4.0f * dom);
      }
      if (p_cc > 0.0f && !cc_delta) {
        float D = ggx_D(m, cc_a2), G = ggx_G2(wo, wi, cc_a2);
        float F = 0.04f + 0.96f * schlick_w(dom);
        f += f3(w_cc * F * D * G / (4.0f * wo.z * wi.z));
        pdf += p_cc * ggx_pdf_vis(wo, m, cc_a2) / (4.0f * dom);
      }
    }
    if (p_glass > 0.0f && !spec_delta) {
      float gp;
      float3 gf = glass_eval(wo, wi, gp);
      f += gf * w_glass;
      pdf += p_glass * gp;
    }
    return f;
  }

  __device__ float3 eval(float3 wo_raw, float3 wi, float& pdf) const {
    // wo_raw: unflipped local direction; flip handled consistently with setup()
    float3 wo = wo_raw;
    if (flipped) { wo.z = -wo.z; wi.z = -wi.z; }
    return eval_local(wo, wi, pdf);
  }
};

struct BsdfSample {
  float3 wi;      // local frame, unflipped
  float3 weight;  // f * |cos| / pdf
  float pdf;      // 0 for delta
  bool delta;
};

// wo is the flipped local wo produced by Bsdf::setup
__device__ bool bsdf_sample(const Bsdf& b, float3 wo, float uc, float2 u, BsdfSample& s) {
  float3 wi;
  s.delta = false;
  s.pdf = 0.0f;
  float c = uc;
  if (c < b.p_diff) {
    wi = sample_cosine_hemisphere(u);
  } else if ((c -= b.p_diff) < b.p_spec) {
    if (b.spec_delta) {
      wi = make_float3(-wo.x, -wo.y, wo.z);
      s.weight = b.F_spec(wo.z) * (b.base_scale / b.p_spec);
      s.delta = true;
    } else {
      float3 m = ggx_sample_vndf(wo, b.alpha, u);
      wi = reflect_dir(wo, m);
      if (wi.z <= 0.0f) return false;
    }
  } else if ((c -= b.p_spec) < b.p_glass) {
    float ug = c / b.p_glass;  // reuse remaining randomness for reflect/refract choice
    if (b.spec_delta) {
      float F = b.in.thin ? fresnel_dielectric(fabsf(wo.z), b.in.ior) : fresnel_dielectric(wo.z, b.in.ior);
      float scale = b.w_glass / b.p_glass;
      if (ug < F) {
        wi = make_float3(-wo.x, -wo.y, wo.z);
        s.weight = f3(scale);
      } else if (b.in.thin) {
        wi = -wo;
        s.weight = b.in.base * scale;
      } else {
        float etap;
        if (!refract_dir(wo, make_float3(0, 0, 1), b.in.ior, etap, wi)) return false;
        s.weight = (wo.z > 0.0f ? b.in.base : f3(1.0f)) * (scale / (etap * etap));
      }
      s.delta = true;
    } else {
      float3 wo_up = wo.z < 0.0f ? -wo : wo;
      float3 m = ggx_sample_vndf(wo_up, b.alpha, u);
      float F = fresnel_dielectric(dot(wo, m), b.in.ior);
      if (b.in.thin) {
        wi = reflect_dir(wo, m);
        if (wi.z <= 0.0f) return false;
        if (ug >= F) wi.z = -wi.z;
      } else if (ug < F) {
        wi = reflect_dir(wo, m);
        if (wo.z * wi.z <= 0.0f) return false;
      } else {
        float etap;
        if (!refract_dir(wo, m, b.in.ior, etap, wi)) return false;
        if (wo.z * wi.z >= 0.0f) return false;
      }
    }
  } else if (b.p_cc > 0.0f) {
    if (b.cc_delta) {
      wi = make_float3(-wo.x, -wo.y, wo.z);
      float F = 0.04f + 0.96f * schlick_w(wo.z);
      s.weight = f3(b.w_cc * F / b.p_cc);
      s.delta = true;
    } else {
      float3 m = ggx_sample_vndf(wo, b.cc_alpha, u);
      wi = reflect_dir(wo, m);
      if (wi.z <= 0.0f) return false;
    }
  } else {
    return false;
  }

  if (!s.delta) {
    float pdf;
    float3 f = b.eval_local(wo, wi, pdf);
    if (pdf <= 0.0f) return false;
    s.weight = f * (fabsf(wi.z) / pdf);
    s.pdf = pdf;
  }
  if (b.flipped) wi.z = -wi.z;
  s.wi = wi;
  return true;
}
