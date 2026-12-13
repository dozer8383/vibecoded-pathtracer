// Optional interactive viewer for pt::Renderer (GLFW window, CUDA-GL interop display).
#pragma once
#include <memory>
#include <string>

#include "pt/renderer.h"

namespace pt {

class Viewer {
 public:
  // window_width/height = 0 -> use the renderer resolution
  explicit Viewer(Renderer& r, const std::string& title = "pathtracer", int window_width = 0, int window_height = 0);
  ~Viewer();
  Viewer(const Viewer&) = delete;
  Viewer& operator=(const Viewer&) = delete;

  // Poll input, update the camera, render `spp` samples (until max_samples) and present.
  // Returns false once the window was closed.
  bool frame(int spp = 1);
  bool is_open() const;
  void close();

  bool key_down(int glfw_key) const;
  bool key_pressed(int glfw_key) const;  // went down during the last frame()
  void mouse_position(double& x, double& y) const;
  double dt() const;    // seconds between the last two frames
  double time() const;  // seconds since the viewer was created

  bool camera_controls = true;  // LMB orbit, RMB/MMB pan, wheel zoom, WASD/QE fly (Shift = fast)
  bool auto_resize = false;     // resize the renderer with the window
  int max_samples = 0;          // stop accumulating at this many spp (0 = unlimited)
  float move_speed = 1.0f;      // fly speed, world units / s

 private:
  struct Impl;
  std::unique_ptr<Impl> d;
};

}  // namespace pt
