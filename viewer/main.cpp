// Standalone C++ viewer: ptview [model.obj] [env.hdr]
// Demonstrates using the core library without Python.
#include <cstdio>
#include <cstring>
#include <string>

#include "pt/renderer.h"
#include "viewer.h"

int main(int argc, char** argv) {
  try {
    pt::Renderer r(1280, 720);
    pt::Material floor_m;
    floor_m.base_color[0] = floor_m.base_color[1] = floor_m.base_color[2] = 0.6f;
    floor_m.roughness = 0.4f;
    uint32_t floor_id = r.add_material(floor_m);
    float quad_p[] = {-10, 0, -10, 10, 0, -10, 10, 0, 10, -10, 0, 10};
    uint32_t quad_i[] = {0, 2, 1, 0, 3, 2};
    r.add_instance(r.add_mesh(quad_p, 4, quad_i, 2), floor_id);

    if (argc > 1) {
      pt::MeshData m = pt::load_obj(argv[1]);
      std::vector<uint32_t> mats;
      for (auto& om : m.materials) {
        pt::Material pm;
        std::memcpy(pm.base_color, om.kd, sizeof(om.kd));
        std::memcpy(pm.emission, om.ke, sizeof(om.ke));
        pm.roughness = om.pr >= 0 ? om.pr : 0.5f;
        mats.push_back(r.add_material(pm));
      }
      std::vector<uint32_t> pm;
      for (uint32_t id : m.material_ids) pm.push_back(mats[id]);
      uint32_t g = r.add_mesh(m.positions.data(), m.positions.size() / 3, m.indices.data(), m.indices.size() / 3,
                              m.normals.empty() ? nullptr : m.normals.data(), m.uvs.empty() ? nullptr : m.uvs.data(),
                              pm.empty() ? nullptr : pm.data());
      r.add_instance(g, 0);
    } else {
      pt::Material gold;
      gold.base_color[0] = 1.0f; gold.base_color[1] = 0.78f; gold.base_color[2] = 0.34f;
      gold.metallic = 1.0f;
      gold.roughness = 0.25f;
      pt::Material glass;
      glass.base_color[0] = glass.base_color[1] = glass.base_color[2] = 1.0f;
      glass.transmission = 1.0f;
      glass.roughness = 0.0f;
      float spheres[] = {-1.2f, 1, 0, 1, 1.2f, 1, 0, 1};
      uint32_t mats[] = {r.add_material(gold), r.add_material(glass)};
      r.add_instance(r.add_spheres(spheres, 2, mats), 0);
    }
    if (argc > 2) {
      int w, h;
      auto env = pt::load_hdr_image(argv[2], w, h);
      r.set_environment_map(env.data(), w, h, 3);
    } else {
      r.environment().color[0] = 0.6f; r.environment().color[1] = 0.7f; r.environment().color[2] = 0.9f;
      r.sun().enabled = true;
    }
    float pos[] = {0, 2, 6}, tgt[] = {0, 1, 0};
    std::memcpy(r.camera().position, pos, sizeof(pos));
    std::memcpy(r.camera().target, tgt, sizeof(tgt));

    pt::Viewer v(r, "ptview");
    v.move_speed = 3.0f;
    while (v.frame(1)) {
      if (v.key_pressed(78 /*N*/)) r.settings().denoise = !r.settings().denoise;
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
