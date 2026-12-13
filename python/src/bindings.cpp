// Thin Python binding over the C++ core (nanobind).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cctype>
#include <cstring>
#include <optional>

#include "pt/renderer.h"
#ifdef PT_HAVE_VIEWER
#include "viewer.h"
#endif

namespace nb = nanobind;
using namespace nb::literals;
using namespace pt;

using FArr = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;
using UArr = nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu>;
using AnyArr = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;

template <class T>
static nb::ndarray<nb::numpy, T> new_array(std::initializer_list<size_t> shape) {
  size_t n = 1;
  for (size_t s : shape) n *= s;
  T* data = new T[n];
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
  return nb::ndarray<nb::numpy, T>(data, shape, owner);
}

template <class T>
static nb::object vec_to_array(const std::vector<T>& v, size_t cols) {
  if (v.empty()) return nb::none();
  auto a = new_array<T>({v.size() / cols, cols});
  std::memcpy(a.data(), v.data(), v.size() * sizeof(T));
  return nb::cast(a);
}

static void set3(float* dst, nb::handle h) {
  if (!PySequence_Check(h.ptr())) {
    float v = nb::cast<float>(h);
    dst[0] = dst[1] = dst[2] = v;
    return;
  }
  size_t i = 0;
  float tmp[3];
  for (nb::handle x : h) {
    if (i < 3) tmp[i] = nb::cast<float>(x);
    ++i;
  }
  if (i != 3) throw nb::value_error("expected a scalar or 3 values");
  std::memcpy(dst, tmp, sizeof(tmp));
}

// Generic keyword-argument constructor: T(**kwargs) sets the named attributes.
template <class T>
static void kw_init(T* self, nb::kwargs kw) {
  nb::object tmp = nb::cast(T());
  for (auto [k, v] : kw) nb::setattr(tmp, k, v);
  new (self) T(nb::cast<T>(tmp));
}

static const float* transform_ptr(const std::optional<FArr>& xf) {
  if (!xf) return nullptr;
  if (xf->size() != 12 && xf->size() != 16) throw nb::value_error("transform must be 3x4 or 4x4 float32");
  return xf->data();
}

#define P3(cls, name)                                                                     \
  def_prop_rw(#name, [](const cls& s) { return nb::make_tuple(s.name[0], s.name[1], s.name[2]); }, \
              [](cls& s, nb::handle h) { set3(s.name, h); })

#ifdef PT_HAVE_VIEWER
static int key_code(nb::handle h) {
  if (nb::isinstance<nb::int_>(h)) return nb::cast<int>(h);
  std::string s = nb::cast<std::string>(h);
  if (s.size() == 1) return std::toupper((unsigned char)s[0]);
  for (auto& c : s) c = (char)std::tolower((unsigned char)c);
  static const std::pair<const char*, int> names[] = {
      {"space", 32},     {"escape", 256}, {"esc", 256},     {"enter", 257},  {"tab", 258},
      {"backspace", 259}, {"right", 262}, {"left", 263},    {"down", 264},   {"up", 265},
      {"pageup", 266},   {"pagedown", 267}, {"home", 268},  {"end", 269},    {"shift", 340},
      {"ctrl", 341},     {"alt", 342},    {"f1", 290},      {"f2", 291},     {"f3", 292},
      {"f4", 293},       {"f5", 294},     {"f6", 295},      {"f7", 296},     {"f8", 297},
      {"f9", 298},       {"f10", 299},    {"f11", 300},     {"f12", 301}};
  for (auto& n : names)
    if (s == n.first) return n.second;
  throw nb::value_error(("unknown key name: " + s).c_str());
}
#endif

NB_MODULE(_pathtracer, m) {
  m.doc() = "GPU path tracer (OptiX, hardware ray tracing) - core bindings";

  nb::enum_<ToneMap>(m, "ToneMap")
      .value("Clamp", ToneMap::Clamp)
      .value("Reinhard", ToneMap::Reinhard)
      .value("ACES", ToneMap::ACES)
      .value("AgX", ToneMap::AgX);

  nb::class_<Material>(m, "Material")
      .def("__init__", &kw_init<Material>)
      .P3(Material, base_color)
      .def_rw("metallic", &Material::metallic)
      .def_rw("roughness", &Material::roughness)
      .def_rw("ior", &Material::ior)
      .def_rw("transmission", &Material::transmission)
      .def_rw("specular", &Material::specular)
      .def_rw("clearcoat", &Material::clearcoat)
      .def_rw("clearcoat_roughness", &Material::clearcoat_roughness)
      .P3(Material, emission)
      .def_rw("emission_strength", &Material::emission_strength)
      .def_rw("emission_two_sided", &Material::emission_two_sided)
      .def_rw("thin_walled", &Material::thin_walled)
      .P3(Material, attenuation_color)
      .def_rw("attenuation_distance", &Material::attenuation_distance)
      .def_rw("normal_strength", &Material::normal_strength)
      .def_rw("base_color_texture", &Material::base_color_texture)
      .def_rw("metallic_roughness_texture", &Material::metallic_roughness_texture)
      .def_rw("normal_texture", &Material::normal_texture)
      .def_rw("emission_texture", &Material::emission_texture)
      .def("copy", [](const Material& s) { return s; })
      .def("__repr__", [](const Material& s) {
        char b[512];
        snprintf(b, sizeof(b),
                 "Material(base_color=(%.3g, %.3g, %.3g), metallic=%.3g, roughness=%.3g, ior=%.3g, transmission=%.3g, "
                 "clearcoat=%.3g, emission=(%.3g, %.3g, %.3g)*%.3g)",
                 s.base_color[0], s.base_color[1], s.base_color[2], s.metallic, s.roughness, s.ior, s.transmission,
                 s.clearcoat, s.emission[0], s.emission[1], s.emission[2], s.emission_strength);
        return std::string(b);
      });

  nb::class_<Camera>(m, "Camera")
      .def("__init__", &kw_init<Camera>)
      .P3(Camera, position)
      .P3(Camera, target)
      .P3(Camera, up)
      .def_rw("fov_y", &Camera::fov_y)
      .def_rw("aperture", &Camera::aperture)
      .def_rw("focus_distance", &Camera::focus_distance);

  nb::class_<Settings>(m, "Settings")
      .def("__init__", &kw_init<Settings>)
      .def_rw("max_depth", &Settings::max_depth)
      .def_rw("rr_depth", &Settings::rr_depth)
      .def_rw("samples_per_launch", &Settings::samples_per_launch)
      .def_rw("clamp_indirect", &Settings::clamp_indirect)
      .def_rw("ser", &Settings::ser)
      .def_rw("env_visible", &Settings::env_visible)
      .def_rw("aovs", &Settings::aovs)
      .def_rw("seed", &Settings::seed)
      .def_rw("tonemap", &Settings::tonemap)
      .def_rw("exposure", &Settings::exposure)
      .def_rw("srgb", &Settings::srgb)
      .def_rw("denoise", &Settings::denoise);

  nb::class_<Environment>(m, "Environment")
      .P3(Environment, color)
      .def_rw("strength", &Environment::strength)
      .def_rw("rotation", &Environment::rotation);

  nb::class_<Sun>(m, "Sun")
      .def_rw("enabled", &Sun::enabled)
      .P3(Sun, direction)
      .P3(Sun, color)
      .def_rw("intensity", &Sun::intensity)
      .def_rw("angular_diameter", &Sun::angular_diameter);

  nb::class_<Stats>(m, "Stats")
      .def_ro("samples", &Stats::samples)
      .def_ro("last_render_ms", &Stats::last_render_ms)
      .def_ro("last_samples_per_second", &Stats::last_samples_per_second)
      .def_ro("num_instances", &Stats::num_instances)
      .def_ro("num_emissive_prims", &Stats::num_emissive_prims)
      .def_ro("gpu_memory_bytes", &Stats::gpu_memory_bytes)
      .def("__repr__", [](const Stats& s) {
        char b[256];
        snprintf(b, sizeof(b), "Stats(samples=%u, last_render_ms=%.2f, Msamples/s=%.1f, instances=%u, lights=%u, gpu_mem=%.1fMB)",
                 s.samples, s.last_render_ms, s.last_samples_per_second * 1e-6, s.num_instances, s.num_emissive_prims,
                 s.gpu_memory_bytes / 1048576.0);
        return std::string(b);
      });

  nb::class_<Renderer>(m, "Renderer")
      .def(nb::init<int, int, int>(), "width"_a = 1280, "height"_a = 720, "device"_a = 0)
      .def("resize", &Renderer::resize, "width"_a, "height"_a)
      .def_prop_ro("width", &Renderer::width)
      .def_prop_ro("height", &Renderer::height)
      // materials
      .def("add_material", &Renderer::add_material, "material"_a)
      .def("set_material", &Renderer::set_material, "id"_a, "material"_a)
      .def("get_material", &Renderer::get_material, "id"_a)
      .def_prop_ro("num_materials", &Renderer::num_materials)
      // textures
      .def(
          "add_texture",
          [](Renderer& r, AnyArr a, bool srgb) {
            if (a.ndim() != 2 && a.ndim() != 3) throw nb::value_error("texture must be HxW or HxWxC");
            int h = (int)a.shape(0), w = (int)a.shape(1), c = a.ndim() == 3 ? (int)a.shape(2) : 1;
            bool is_float;
            if (a.dtype() == nb::dtype<uint8_t>()) is_float = false;
            else if (a.dtype() == nb::dtype<float>()) is_float = true;
            else throw nb::type_error("texture dtype must be uint8 or float32");
            return r.add_texture(a.data(), w, h, c, is_float, srgb);
          },
          "image"_a, "srgb"_a = true)
      .def("remove_texture", &Renderer::remove_texture, "id"_a)
      // geometry
      .def(
          "add_mesh",
          [](Renderer& r, FArr pos, UArr idx, std::optional<FArr> nrm, std::optional<FArr> uv, std::optional<UArr> pm) {
            if (pos.size() % 3 || idx.size() % 3) throw nb::value_error("positions/indices must be Nx3");
            size_t nv = pos.size() / 3, nt = idx.size() / 3;
            if (nrm && nrm->size() != nv * 3) throw nb::value_error("normals must match positions");
            if (uv && uv->size() != nv * 2) throw nb::value_error("uvs must be Nx2");
            if (pm && pm->size() != nt) throw nb::value_error("prim_materials must have one entry per triangle");
            const float* np = nrm ? nrm->data() : nullptr;
            const float* up = uv ? uv->data() : nullptr;
            const uint32_t* mp = pm ? pm->data() : nullptr;
            nb::gil_scoped_release g;
            return r.add_mesh(pos.data(), nv, idx.data(), nt, np, up, mp);
          },
          "positions"_a, "indices"_a, "normals"_a = nb::none(), "uvs"_a = nb::none(), "prim_materials"_a = nb::none())
      .def(
          "add_spheres",
          [](Renderer& r, FArr s, std::optional<UArr> pm) {
            if (s.size() % 4) throw nb::value_error("spheres must be Nx4 (x, y, z, radius)");
            size_t n = s.size() / 4;
            if (pm && pm->size() != n) throw nb::value_error("prim_materials must have one entry per sphere");
            const uint32_t* mp = pm ? pm->data() : nullptr;
            nb::gil_scoped_release g;
            return r.add_spheres(s.data(), n, mp);
          },
          "spheres"_a, "prim_materials"_a = nb::none())
      .def("remove_geometry", &Renderer::remove_geometry, "id"_a)
      // instances
      .def(
          "add_instance",
          [](Renderer& r, uint32_t g, uint32_t m, std::optional<FArr> xf) { return r.add_instance(g, m, transform_ptr(xf)); },
          "geometry"_a, "material"_a = 0, "transform"_a = nb::none())
      .def(
          "set_instance_transform",
          [](Renderer& r, uint32_t id, FArr xf) { r.set_instance_transform(id, transform_ptr(xf)); }, "id"_a,
          "transform"_a)
      .def("set_instance_material", &Renderer::set_instance_material, "id"_a, "material"_a)
      .def("set_instance_visible", &Renderer::set_instance_visible, "id"_a, "visible"_a)
      .def("remove_instance", &Renderer::remove_instance, "id"_a)
      .def("instance_alive", &Renderer::instance_alive, "id"_a)
      .def("clear_scene", &Renderer::clear_scene)
      // lighting
      .def(
          "set_environment_map",
          [](Renderer& r, FArr a) {
            if (a.ndim() != 3 || (a.shape(2) != 3 && a.shape(2) != 4)) throw nb::value_error("env map must be HxWx3/4 float32");
            r.set_environment_map(a.data(), (int)a.shape(1), (int)a.shape(0), (int)a.shape(2));
          },
          "image"_a)
      .def("clear_environment_map", &Renderer::clear_environment_map)
      .def_prop_ro("environment", &Renderer::environment, nb::rv_policy::reference_internal)
      .def_prop_ro("sun", &Renderer::sun, nb::rv_policy::reference_internal)
      .def_prop_ro("camera", &Renderer::camera, nb::rv_policy::reference_internal)
      .def_prop_ro("settings", &Renderer::settings, nb::rv_policy::reference_internal)
      // rendering
      .def("render", &Renderer::render, "samples"_a = 1, nb::call_guard<nb::gil_scoped_release>())
      .def("reset", &Renderer::reset)
      .def_prop_ro("sample_count", &Renderer::sample_count)
      .def_prop_ro("stats", &Renderer::stats)
      .def(
          "color",
          [](Renderer& r, std::optional<bool> denoise) {
            auto a = new_array<float>({(size_t)r.height(), (size_t)r.width(), 4});
            bool old = r.settings().denoise;
            if (denoise) r.settings().denoise = *denoise;
            {
              nb::gil_scoped_release g;
              r.read_color(a.data());
            }
            r.settings().denoise = old;
            return a;
          },
          "denoise"_a = nb::none(), "Linear HDR RGBA float32 image (H, W, 4).")
      .def(
          "ldr",
          [](Renderer& r, std::optional<bool> denoise) {
            auto a = new_array<uint8_t>({(size_t)r.height(), (size_t)r.width(), 4});
            bool old = r.settings().denoise;
            if (denoise) r.settings().denoise = *denoise;
            {
              nb::gil_scoped_release g;
              r.read_ldr(a.data());
            }
            r.settings().denoise = old;
            return a;
          },
          "denoise"_a = nb::none(), "Tone mapped RGBA uint8 image (H, W, 4).")
      .def(
          "albedo",
          [](Renderer& r) {
            auto a = new_array<float>({(size_t)r.height(), (size_t)r.width(), 4});
            r.read_aov(Output::Albedo, a.data());
            return a;
          })
      .def("normal", [](Renderer& r) {
        auto a = new_array<float>({(size_t)r.height(), (size_t)r.width(), 4});
        r.read_aov(Output::Normal, a.data());
        return a;
      });

  // ---- loaders ----
  m.def(
      "load_obj",
      [](const std::string& path) {
        MeshData md;
        {
          nb::gil_scoped_release g;
          md = load_obj(path);
        }
        nb::dict d;
        d["positions"] = vec_to_array(md.positions, 3);
        d["normals"] = vec_to_array(md.normals, 3);
        d["uvs"] = vec_to_array(md.uvs, 2);
        d["indices"] = vec_to_array(md.indices, 3);
        d["material_ids"] = md.material_ids.empty() ? nb::none() : vec_to_array(md.material_ids, 1);
        nb::list mats;
        for (auto& om : md.materials) {
          nb::dict o;
          o["name"] = om.name;
          o["kd"] = nb::make_tuple(om.kd[0], om.kd[1], om.kd[2]);
          o["ks"] = nb::make_tuple(om.ks[0], om.ks[1], om.ks[2]);
          o["ke"] = nb::make_tuple(om.ke[0], om.ke[1], om.ke[2]);
          o["ns"] = om.ns;
          o["ni"] = om.ni;
          o["d"] = om.d;
          o["pr"] = om.pr;
          o["pm"] = om.pm;
          o["illum"] = om.illum;
          o["map_kd"] = om.map_kd;
          o["map_bump"] = om.map_bump;
          o["map_ke"] = om.map_ke;
          o["map_pr"] = om.map_pr;
          o["map_pm"] = om.map_pm;
          mats.append(o);
        }
        d["materials"] = mats;
        return d;
      },
      "path"_a, "Parse a Wavefront OBJ (+MTL). Returns a dict of numpy arrays and material dicts.");

  m.def(
      "load_hdr",
      [](const std::string& path) {
        int w = 0, h = 0;
        std::vector<float> img;
        {
          nb::gil_scoped_release g;
          img = load_hdr_image(path, w, h);
        }
        auto a = new_array<float>({(size_t)h, (size_t)w, 3});
        std::memcpy(a.data(), img.data(), img.size() * sizeof(float));
        return a;
      },
      "path"_a, "Load a Radiance .hdr or .pfm image as float32 (H, W, 3).");

#ifdef PT_HAVE_VIEWER
  m.attr("HAVE_VIEWER") = true;
  nb::class_<Viewer>(m, "Viewer")
      .def(nb::init<Renderer&, const std::string&, int, int>(), "renderer"_a, "title"_a = "pathtracer", "width"_a = 0,
           "height"_a = 0, nb::keep_alive<1, 2>())
      .def("frame", &Viewer::frame, "spp"_a = 1, nb::call_guard<nb::gil_scoped_release>(),
           "Handle input, render spp samples and display. Returns False once the window is closed.")
      .def_prop_ro("is_open", &Viewer::is_open)
      .def("close", &Viewer::close)
      .def("key_down", [](const Viewer& v, nb::handle k) { return v.key_down(key_code(k)); }, "key"_a)
      .def("key_pressed", [](const Viewer& v, nb::handle k) { return v.key_pressed(key_code(k)); }, "key"_a)
      .def_prop_ro("mouse_position", [](const Viewer& v) {
        double x, y;
        v.mouse_position(x, y);
        return nb::make_tuple(x, y);
      })
      .def_prop_ro("dt", &Viewer::dt)
      .def_prop_ro("time", &Viewer::time)
      .def_rw("camera_controls", &Viewer::camera_controls)
      .def_rw("auto_resize", &Viewer::auto_resize)
      .def_rw("max_samples", &Viewer::max_samples)
      .def_rw("move_speed", &Viewer::move_speed);
#else
  m.attr("HAVE_VIEWER") = false;
#endif
}
