// Public C++ API of the path tracer core. No CUDA/OptiX types leak through this header, so the
// renderer can be embedded in any host program (the Python module is just one client).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pt {

struct Material {
  float base_color[3] = {0.8f, 0.8f, 0.8f};
  float metallic = 0.0f;
  float roughness = 0.5f;
  float ior = 1.5f;
  float transmission = 0.0f;       // 0 = opaque, 1 = glass/liquid
  float specular = 1.0f;           // scale on the dielectric Fresnel reflectance
  float clearcoat = 0.0f;
  float clearcoat_roughness = 0.03f;
  float emission[3] = {0.0f, 0.0f, 0.0f};
  float emission_strength = 1.0f;
  bool emission_two_sided = false;
  bool thin_walled = false;        // transmission without refraction (sheets, leaves, soap film)
  float attenuation_color[3] = {1.0f, 1.0f, 1.0f};  // Beer-Lambert tint for transmissive volumes
  float attenuation_distance = 0.0f;                // distance at which attenuation_color is reached (0 = off)
  float normal_strength = 1.0f;
  int32_t base_color_texture = -1;
  int32_t metallic_roughness_texture = -1;  // glTF: G = roughness, B = metallic (multiplied with factors)
  int32_t normal_texture = -1;              // tangent space normal map
  int32_t emission_texture = -1;
};

struct Camera {
  float position[3] = {0.0f, 1.0f, 5.0f};
  float target[3] = {0.0f, 1.0f, 0.0f};
  float up[3] = {0.0f, 1.0f, 0.0f};
  float fov_y = 45.0f;           // vertical field of view, degrees
  float aperture = 0.0f;         // lens radius (world units); 0 = pinhole
  float focus_distance = 0.0f;   // 0 = distance to target
};

enum class ToneMap : int { Clamp = 0, Reinhard = 1, ACES = 2, AgX = 3 };

struct Settings {
  int max_depth = 8;             // max path segments after the camera ray
  int rr_depth = 3;              // start Russian roulette at this bounce
  int samples_per_launch = 0;    // spp per GPU launch; 0 = auto (batches sized to ~25 ms per launch)
  float clamp_indirect = 0.0f;   // firefly clamp on indirect contributions (0 = off, biased when on)
  bool ser = true;               // Shader Execution Reordering
  bool env_visible = true;       // environment visible directly to the camera
  bool aovs = true;              // accumulate albedo/normal (needed by the denoiser)
  uint32_t seed = 0;
  // display / output (changing these never resets accumulation)
  ToneMap tonemap = ToneMap::AgX;
  float exposure = 0.0f;         // EV
  bool srgb = true;              // sRGB OETF for LDR output (ignored by AgX which outputs display-encoded)
  bool denoise = false;          // OptiX AI denoiser on output
};

struct Environment {
  float color[3] = {1.0f, 1.0f, 1.0f};  // multiplier for the map, or constant sky color without a map
  float strength = 1.0f;
  float rotation = 0.0f;                // degrees around +Y
};

struct Sun {
  bool enabled = false;
  float direction[3] = {0.3f, 1.0f, 0.2f};  // towards the sun
  float color[3] = {1.0f, 0.95f, 0.9f};
  float intensity = 5.0f;                   // irradiance at normal incidence
  float angular_diameter = 0.53f;           // degrees; 0 = perfectly sharp shadows
};

struct Stats {
  uint32_t samples = 0;
  double last_render_ms = 0.0;
  double last_samples_per_second = 0.0;  // pixel samples / s of the last render() call
  uint32_t num_instances = 0;
  uint32_t num_emissive_prims = 0;
  size_t gpu_memory_bytes = 0;
};

enum class Output : int { Color = 0, Albedo = 1, Normal = 2 };

class Renderer {
 public:
  Renderer(int width, int height, int device = 0);
  ~Renderer();
  Renderer(const Renderer&) = delete;
  Renderer& operator=(const Renderer&) = delete;

  // --- framebuffer ---
  void resize(int width, int height);
  int width() const;
  int height() const;

  // --- materials ---
  uint32_t add_material(const Material& m);
  void set_material(uint32_t id, const Material& m);
  Material get_material(uint32_t id) const;
  uint32_t num_materials() const;

  // --- textures (data row 0 = top of image) ---
  uint32_t add_texture(const void* data, int width, int height, int channels, bool is_float, bool srgb);
  void remove_texture(uint32_t id);

  // --- geometry (object space). Returns a geometry id that can be instanced many times ---
  uint32_t add_mesh(const float* positions, size_t num_vertices, const uint32_t* indices, size_t num_triangles,
                    const float* normals = nullptr, const float* uvs = nullptr,
                    const uint32_t* prim_materials = nullptr);
  uint32_t add_spheres(const float* centers_radii /* xyzr */, size_t count, const uint32_t* prim_materials = nullptr);
  void remove_geometry(uint32_t id);  // also removes all of its instances

  // --- instances (3x4 row-major object->world) ---
  uint32_t add_instance(uint32_t geometry, uint32_t material, const float* transform12 = nullptr);
  void set_instance_transform(uint32_t id, const float* transform12);
  void set_instance_material(uint32_t id, uint32_t material);
  void set_instance_visible(uint32_t id, bool visible);
  void remove_instance(uint32_t id);
  bool instance_alive(uint32_t id) const;
  void clear_scene();  // removes all instances and geometry (materials/textures are kept)

  // --- lighting ---
  void set_environment_map(const float* data, int width, int height, int channels);
  void clear_environment_map();
  Environment& environment();
  Sun& sun();

  // --- camera & settings (edit in place; accumulation resets automatically when needed) ---
  Camera& camera();
  Settings& settings();

  // --- rendering ---
  void render(int samples);  // adds `samples` spp to the accumulation buffer (blocking)
  void reset();              // restart accumulation
  uint32_t sample_count() const;
  Stats stats() const;

  // --- output ---
  void read_color(float* rgba) const;          // linear HDR (denoised if settings.denoise)
  void read_ldr(uint8_t* rgba) const;          // tone mapped 8-bit RGBA
  void read_aov(Output which, float* rgba) const;
  // Resolve + tonemap into an internal device buffer and return its CUDA device pointer (uchar4).
  // Used by viewers for zero-copy display.
  const void* update_display_device();
  void* cuda_stream() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> d;
};

// --- loaders (pure CPU) -----------------------------------------------------------------------
struct ObjMaterial {
  std::string name;
  float kd[3] = {0.8f, 0.8f, 0.8f};
  float ks[3] = {0.0f, 0.0f, 0.0f};
  float ke[3] = {0.0f, 0.0f, 0.0f};
  float ns = 0.0f;
  float ni = 1.5f;
  float d = 1.0f;
  float pr = -1.0f, pm = -1.0f;  // PBR extension (roughness/metallic) if present
  int illum = 2;
  std::string map_kd, map_bump, map_ke, map_pr, map_pm;
};

struct MeshData {
  std::vector<float> positions;  // xyz
  std::vector<float> normals;    // xyz or empty
  std::vector<float> uvs;        // uv or empty
  std::vector<uint32_t> indices;
  std::vector<uint32_t> material_ids;  // per triangle index into `materials` (or empty)
  std::vector<ObjMaterial> materials;
};

MeshData load_obj(const std::string& path);
// Radiance .hdr (RGBE) or .pfm; returns RGB float, row 0 = top.
std::vector<float> load_hdr_image(const std::string& path, int& width, int& height);

}  // namespace pt
