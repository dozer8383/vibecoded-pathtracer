#include "viewer.h"

#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace pt {

namespace {
struct V3 {
  float x, y, z;
};
V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 add(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 mul(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
float len(V3 a) { return std::sqrt(dot(a, a)); }
V3 norm(V3 a) { float l = len(a); return l > 0 ? mul(a, 1.0f / l) : a; }
V3 ld(const float* f) { return {f[0], f[1], f[2]}; }
void st(float* f, V3 v) { f[0] = v.x; f[1] = v.y; f[2] = v.z; }
int g_glfw_refs = 0;
}  // namespace

struct Viewer::Impl {
  Renderer& r;
  GLFWwindow* win = nullptr;
  GLuint tex = 0;
  int tex_w = 0, tex_h = 0;
  cudaGraphicsResource_t res = nullptr;
  bool interop = true;
  std::vector<uint8_t> host_pixels;
  double last_x = 0, last_y = 0;
  bool dragging[3] = {false, false, false};
  double scroll = 0;
  bool keys[GLFW_KEY_LAST + 1] = {};
  bool prev_keys[GLFW_KEY_LAST + 1] = {};
  std::chrono::steady_clock::time_point t0, t_last;
  double dt = 0;
  double title_timer = 0;

  explicit Impl(Renderer& rr) : r(rr) {}

  static void scroll_cb(GLFWwindow* w, double, double dy) {
    static_cast<Impl*>(glfwGetWindowUserPointer(w))->scroll += dy;
  }

  void create_texture() {
    if (res) { cudaGraphicsUnregisterResource(res); res = nullptr; }
    if (tex) glDeleteTextures(1, &tex);
    tex_w = r.width();
    tex_h = r.height();
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, tex_w, tex_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    if (interop) {
      if (cudaGraphicsGLRegisterImage(&res, tex, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard) != cudaSuccess) {
        cudaGetLastError();
        res = nullptr;
        interop = false;
        fprintf(stderr, "[viewer] CUDA-GL interop unavailable, using host copies\n");
      }
    }
  }

  void upload() {
    const void* dev = r.update_display_device();
    cudaStream_t s = static_cast<cudaStream_t>(r.cuda_stream());
    size_t row = (size_t)tex_w * 4;
    if (interop && res) {
      cudaArray_t arr;
      cudaGraphicsMapResources(1, &res, s);
      cudaGraphicsSubResourceGetMappedArray(&arr, res, 0, 0);
      cudaMemcpy2DToArrayAsync(arr, 0, 0, dev, row, row, tex_h, cudaMemcpyDeviceToDevice, s);
      cudaGraphicsUnmapResources(1, &res, s);
      cudaStreamSynchronize(s);
    } else {
      host_pixels.resize(row * tex_h);
      cudaMemcpyAsync(host_pixels.data(), dev, host_pixels.size(), cudaMemcpyDeviceToHost, s);
      cudaStreamSynchronize(s);
      glBindTexture(GL_TEXTURE_2D, tex);
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, tex_w, tex_h, GL_RGBA, GL_UNSIGNED_BYTE, host_pixels.data());
    }
  }

  void draw() {
    int fw, fh;
    glfwGetFramebufferSize(win, &fw, &fh);
    glViewport(0, 0, fw, fh);
    glClearColor(0.05f, 0.05f, 0.05f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    // letterbox to preserve the render aspect ratio
    float ra = (float)tex_w / tex_h, wa = (float)fw / std::max(fh, 1);
    float sx = 1, sy = 1;
    if (wa > ra) sx = ra / wa; else sy = wa / ra;
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, tex);
    glBegin(GL_QUADS);  // image row 0 is the top
    glTexCoord2f(0, 1); glVertex2f(-sx, -sy);
    glTexCoord2f(1, 1); glVertex2f(sx, -sy);
    glTexCoord2f(1, 0); glVertex2f(sx, sy);
    glTexCoord2f(0, 0); glVertex2f(-sx, sy);
    glEnd();
    glDisable(GL_TEXTURE_2D);
    glfwSwapBuffers(win);
  }

  void controls(float move_speed) {
    Camera& c = r.camera();
    V3 pos = ld(c.position), tgt = ld(c.target), up = norm(ld(c.up));
    V3 off = sub(pos, tgt);
    float dist = len(off);
    if (dist <= 1e-6f) dist = 1e-6f;
    V3 fwd = mul(off, -1.0f / dist);
    V3 right = norm(cross(fwd, up));
    if (len(right) < 1e-6f) right = {1, 0, 0};
    double x, y;
    glfwGetCursorPos(win, &x, &y);
    double dx = x - last_x, dy = y - last_y;
    last_x = x;
    last_y = y;
    bool changed = false;
    int ww, wh;
    glfwGetWindowSize(win, &ww, &wh);
    if (dragging[0] && (dx != 0 || dy != 0)) {  // orbit around target
      float yaw = -(float)dx * 0.005f, pitch = -(float)dy * 0.005f;
      auto rot = [](V3 v, V3 k, float a) {  // Rodrigues
        float ca = std::cos(a), sa = std::sin(a);
        return add(add(mul(v, ca), mul(cross(k, v), sa)), mul(k, dot(k, v) * (1 - ca)));
      };
      V3 o = rot(off, up, yaw);
      V3 rr = norm(cross(mul(o, -1.0f), up));
      V3 o2 = rot(o, rr, pitch);
      if (std::fabs(dot(norm(o2), up)) < 0.995f) o = o2;
      pos = add(tgt, o);
      changed = true;
    }
    if ((dragging[1] || dragging[2]) && (dx != 0 || dy != 0)) {  // pan
      float scale = 2.0f * dist * std::tan(c.fov_y * 3.14159265f / 360.0f) / std::max(wh, 1);
      V3 vup = cross(right, fwd);
      V3 t = add(mul(right, -(float)dx * scale), mul(vup, (float)dy * scale));
      pos = add(pos, t);
      tgt = add(tgt, t);
      changed = true;
    }
    if (scroll != 0) {
      float f = std::pow(0.88f, (float)scroll);
      pos = add(tgt, mul(off, f));
      scroll = 0;
      changed = true;
    }
    V3 mv = {0, 0, 0};
    if (keys[GLFW_KEY_W]) mv = add(mv, fwd);
    if (keys[GLFW_KEY_S]) mv = sub(mv, fwd);
    if (keys[GLFW_KEY_D]) mv = add(mv, right);
    if (keys[GLFW_KEY_A]) mv = sub(mv, right);
    if (keys[GLFW_KEY_E]) mv = add(mv, up);
    if (keys[GLFW_KEY_Q]) mv = sub(mv, up);
    if (len(mv) > 0) {
      float sp = move_speed * (keys[GLFW_KEY_LEFT_SHIFT] ? 5.0f : 1.0f) * (float)dt;
      V3 t = mul(norm(mv), sp);
      pos = add(pos, t);
      tgt = add(tgt, t);
      changed = true;
    }
    if (changed) {
      st(c.position, pos);
      st(c.target, tgt);
    }
  }
};

Viewer::Viewer(Renderer& r, const std::string& title, int ww, int wh) : d(new Impl(r)) {
  if (g_glfw_refs++ == 0 && !glfwInit()) {
    g_glfw_refs = 0;
    throw std::runtime_error("glfwInit failed (no display?)");
  }
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 2);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
  d->win = glfwCreateWindow(ww > 0 ? ww : r.width(), wh > 0 ? wh : r.height(), title.c_str(), nullptr, nullptr);
  if (!d->win) {
    if (--g_glfw_refs == 0) glfwTerminate();
    throw std::runtime_error("failed to create GLFW window");
  }
  glfwSetWindowUserPointer(d->win, d.get());
  glfwSetScrollCallback(d->win, Impl::scroll_cb);
  glfwMakeContextCurrent(d->win);
  glfwSwapInterval(0);
  d->create_texture();
  glfwGetCursorPos(d->win, &d->last_x, &d->last_y);
  d->t0 = d->t_last = std::chrono::steady_clock::now();
}

Viewer::~Viewer() { close(); }

void Viewer::close() {
  if (!d->win) return;
  glfwMakeContextCurrent(d->win);
  if (d->res) cudaGraphicsUnregisterResource(d->res);
  if (d->tex) glDeleteTextures(1, &d->tex);
  d->res = nullptr;
  d->tex = 0;
  glfwDestroyWindow(d->win);
  d->win = nullptr;
  if (--g_glfw_refs == 0) glfwTerminate();
}

bool Viewer::is_open() const { return d->win && !glfwWindowShouldClose(d->win); }

bool Viewer::frame(int spp) {
  if (!d->win) return false;
  glfwMakeContextCurrent(d->win);
  auto now = std::chrono::steady_clock::now();
  d->dt = std::chrono::duration<double>(now - d->t_last).count();
  d->t_last = now;
  std::memcpy(d->prev_keys, d->keys, sizeof(d->keys));
  glfwPollEvents();
  if (glfwWindowShouldClose(d->win)) {
    close();
    return false;
  }
  for (int k = GLFW_KEY_SPACE; k <= GLFW_KEY_LAST; ++k) d->keys[k] = glfwGetKey(d->win, k) == GLFW_PRESS;
  for (int b = 0; b < 3; ++b) d->dragging[b] = glfwGetMouseButton(d->win, b) == GLFW_PRESS;
  if (d->keys[GLFW_KEY_ESCAPE]) {
    close();
    return false;
  }
  if (camera_controls) d->controls(move_speed);
  if (auto_resize) {
    int fw, fh;
    glfwGetFramebufferSize(d->win, &fw, &fh);
    if (fw > 0 && fh > 0 && (fw != d->r.width() || fh != d->r.height())) d->r.resize(fw, fh);
  }
  if (d->r.width() != d->tex_w || d->r.height() != d->tex_h) d->create_texture();
  // render() resets automatically on camera/scene/settings changes
  bool want = max_samples <= 0 || (int)d->r.sample_count() < max_samples;
  if (want) d->r.render(spp);
  d->upload();
  d->draw();
  d->title_timer += d->dt;
  if (d->title_timer > 0.25) {
    d->title_timer = 0;
    Stats s = d->r.stats();
    char t[256];
    snprintf(t, sizeof(t), "pathtracer | %u spp | %.2f ms/launch | %.0f Msamples/s | %dx%d%s", s.samples,
             s.last_render_ms, s.last_samples_per_second * 1e-6, d->r.width(), d->r.height(),
             d->r.settings().denoise ? " | denoised" : "");
    glfwSetWindowTitle(d->win, t);
  }
  if (!want) std::this_thread::sleep_for(std::chrono::milliseconds(8));  // converged: idle
  return true;
}

bool Viewer::key_down(int k) const { return k >= 0 && k <= GLFW_KEY_LAST && d->keys[k]; }
bool Viewer::key_pressed(int k) const { return k >= 0 && k <= GLFW_KEY_LAST && d->keys[k] && !d->prev_keys[k]; }
void Viewer::mouse_position(double& x, double& y) const { x = d->last_x; y = d->last_y; }
double Viewer::dt() const { return d->dt; }
double Viewer::time() const {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - d->t0).count();
}

}  // namespace pt
