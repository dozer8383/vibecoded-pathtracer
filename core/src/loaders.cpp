// CPU-side asset loaders: Wavefront OBJ/MTL, Radiance HDR (RGBE) and PFM.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "pt/renderer.h"

namespace pt {

static std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static std::string dir_of(const std::string& p) {
  size_t s = p.find_last_of("/\\");
  return s == std::string::npos ? std::string() : p.substr(0, s + 1);
}

static const char* skip_ws(const char* s) {
  while (*s == ' ' || *s == '\t') ++s;
  return s;
}

static std::string rest_of_line(const char* s) {
  s = skip_ws(s);
  const char* e = s;
  while (*e && *e != '\n' && *e != '\r') ++e;
  while (e > s && (e[-1] == ' ' || e[-1] == '\t')) --e;
  return std::string(s, e);
}

// texture statements may contain options (-bm 1.0 file.png): take the last token
static std::string tex_path(const char* s) {
  std::string line = rest_of_line(s);
  size_t p = line.find_last_of(" \t");
  return p == std::string::npos ? line : line.substr(p + 1);
}

static void parse_mtl(const std::string& path, std::vector<ObjMaterial>& mats,
                      std::unordered_map<std::string, int>& names) {
  std::string text;
  try {
    text = read_file(path);
  } catch (...) {
    fprintf(stderr, "[pt] warning: material library not found: %s\n", path.c_str());
    return;
  }
  std::string dir = dir_of(path);
  ObjMaterial* cur = nullptr;
  const char* s = text.c_str();
  while (*s) {
    s = skip_ws(s);
    const char* line = s;
    while (*s && *s != '\n') ++s;
    if (*s) ++s;
    auto key = [&](const char* k) {
      size_t n = strlen(k);
      return strncmp(line, k, n) == 0 && (line[n] == ' ' || line[n] == '\t');
    };
    auto f3 = [&](size_t off, float* out) {
      char* e;
      const char* p = line + off;
      out[0] = strtof(p, &e);
      if (e == p) return;
      p = e;
      float y = strtof(p, &e);
      if (e == p) { out[1] = out[2] = out[0]; return; }
      out[1] = y;
      p = e;
      out[2] = strtof(p, &e);
    };
    if (key("newmtl")) {
      mats.emplace_back();
      cur = &mats.back();
      cur->name = rest_of_line(line + 6);
      names[cur->name] = (int)mats.size() - 1;
    } else if (!cur) {
      continue;
    } else if (key("Kd")) f3(2, cur->kd);
    else if (key("Ks")) f3(2, cur->ks);
    else if (key("Ke")) f3(2, cur->ke);
    else if (key("Ns")) cur->ns = strtof(line + 2, nullptr);
    else if (key("Ni")) cur->ni = strtof(line + 2, nullptr);
    else if (key("d")) cur->d = strtof(line + 1, nullptr);
    else if (key("Tr")) cur->d = 1.0f - strtof(line + 2, nullptr);
    else if (key("Pr")) cur->pr = strtof(line + 2, nullptr);
    else if (key("Pm")) cur->pm = strtof(line + 2, nullptr);
    else if (key("illum")) cur->illum = atoi(line + 5);
    else if (key("map_Kd")) cur->map_kd = dir + tex_path(line + 6);
    else if (key("map_Ke")) cur->map_ke = dir + tex_path(line + 6);
    else if (key("map_Pr")) cur->map_pr = dir + tex_path(line + 6);
    else if (key("map_Pm")) cur->map_pm = dir + tex_path(line + 6);
    else if (key("map_Bump") || key("map_bump")) cur->map_bump = dir + tex_path(line + 8);
    else if (key("bump")) cur->map_bump = dir + tex_path(line + 4);
    else if (key("norm")) cur->map_bump = dir + tex_path(line + 4);
  }
}

struct VKey {
  int v, t, n;
  bool operator==(const VKey& o) const { return v == o.v && t == o.t && n == o.n; }
};
struct VKeyHash {
  size_t operator()(const VKey& k) const {
    uint64_t h = (uint64_t)(uint32_t)k.v * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)(uint32_t)k.t * 0xC2B2AE3D27D4EB4Full + (h << 6) + (h >> 2);
    h ^= (uint64_t)(uint32_t)k.n * 0x165667B19E3779F9ull + (h << 6) + (h >> 2);
    return (size_t)h;
  }
};

MeshData load_obj(const std::string& path) {
  std::string text = read_file(path);
  std::string dir = dir_of(path);
  std::vector<float> v, vt, vn;
  MeshData out;
  std::unordered_map<std::string, int> mat_names;
  std::unordered_map<VKey, uint32_t, VKeyHash> remap;
  int cur_mat = -1;
  bool any_mat = false;
  bool any_uv = false, any_n = false;
  std::vector<uint32_t> face;
  std::vector<int> tri_mat;

  const char* s = text.c_str();
  while (*s) {
    s = skip_ws(s);
    const char* line = s;
    while (*s && *s != '\n') ++s;
    if (*s) ++s;
    if (line[0] == 'v' && (line[1] == ' ' || line[1] == '\t')) {
      char* e;
      float x = strtof(line + 2, &e), y = strtof(e, &e), z = strtof(e, &e);
      v.push_back(x); v.push_back(y); v.push_back(z);
    } else if (line[0] == 'v' && line[1] == 't') {
      char* e;
      float x = strtof(line + 3, &e), y = strtof(e, &e);
      vt.push_back(x); vt.push_back(y);
    } else if (line[0] == 'v' && line[1] == 'n') {
      char* e;
      float x = strtof(line + 3, &e), y = strtof(e, &e), z = strtof(e, &e);
      vn.push_back(x); vn.push_back(y); vn.push_back(z);
    } else if (line[0] == 'f' && (line[1] == ' ' || line[1] == '\t')) {
      face.clear();
      const char* p = line + 2;
      int nv = (int)v.size() / 3, nt = (int)vt.size() / 2, nn = (int)vn.size() / 3;
      while (true) {
        p = skip_ws(p);
        if (*p == '\0' || *p == '\n' || *p == '\r' || *p == '#') break;
        char* e;
        long vi = strtol(p, &e, 10);
        if (e == p) break;
        p = e;
        long ti = 0, ni = 0;
        if (*p == '/') {
          ++p;
          if (*p != '/') { ti = strtol(p, &e, 10); p = e; }
          if (*p == '/') { ++p; ni = strtol(p, &e, 10); p = e; }
        }
        VKey k;
        k.v = vi > 0 ? (int)vi - 1 : nv + (int)vi;
        k.t = ti > 0 ? (int)ti - 1 : (ti < 0 ? nt + (int)ti : -1);
        k.n = ni > 0 ? (int)ni - 1 : (ni < 0 ? nn + (int)ni : -1);
        if (k.v < 0 || k.v >= nv) throw std::runtime_error("OBJ: vertex index out of range in " + path);
        if (k.t >= nt) k.t = -1;
        if (k.n >= nn) k.n = -1;
        auto it = remap.find(k);
        uint32_t idx;
        if (it == remap.end()) {
          idx = (uint32_t)(out.positions.size() / 3);
          remap.emplace(k, idx);
          out.positions.insert(out.positions.end(), {v[k.v * 3], v[k.v * 3 + 1], v[k.v * 3 + 2]});
          if (k.t >= 0) { out.uvs.insert(out.uvs.end(), {vt[k.t * 2], vt[k.t * 2 + 1]}); any_uv = true; }
          else out.uvs.insert(out.uvs.end(), {0.0f, 0.0f});
          if (k.n >= 0) { out.normals.insert(out.normals.end(), {vn[k.n * 3], vn[k.n * 3 + 1], vn[k.n * 3 + 2]}); any_n = true; }
          else out.normals.insert(out.normals.end(), {0.0f, 0.0f, 0.0f});
        } else {
          idx = it->second;
        }
        face.push_back(idx);
      }
      for (size_t i = 2; i < face.size(); ++i) {
        out.indices.insert(out.indices.end(), {face[0], face[i - 1], face[i]});
        tri_mat.push_back(cur_mat);
      }
    } else if (strncmp(line, "usemtl", 6) == 0) {
      std::string name = rest_of_line(line + 6);
      auto it = mat_names.find(name);
      if (it == mat_names.end()) {
        ObjMaterial m;
        m.name = name;
        out.materials.push_back(m);
        cur_mat = (int)out.materials.size() - 1;
        mat_names[name] = cur_mat;
      } else {
        cur_mat = it->second;
      }
      any_mat = true;
    } else if (strncmp(line, "mtllib", 6) == 0) {
      std::string lib = rest_of_line(line + 6);
      size_t before = out.materials.size();
      std::unordered_map<std::string, int> names;
      std::vector<ObjMaterial> mats;
      parse_mtl(dir + lib, mats, names);
      for (auto& m : mats) {
        auto it = mat_names.find(m.name);
        if (it != mat_names.end()) out.materials[it->second] = m;
        else { out.materials.push_back(m); mat_names[m.name] = (int)out.materials.size() - 1; }
      }
      (void)before;
    }
  }
  if (!any_uv) out.uvs.clear();
  if (!any_n) out.normals.clear();
  if (any_mat) {
    int default_id = -1;
    out.material_ids.resize(tri_mat.size());
    for (size_t i = 0; i < tri_mat.size(); ++i) {
      int m = tri_mat[i];
      if (m < 0) {
        if (default_id < 0) {
          out.materials.emplace_back();
          out.materials.back().name = "__default";
          default_id = (int)out.materials.size() - 1;
        }
        m = default_id;
      }
      out.material_ids[i] = (uint32_t)m;
    }
  }
  return out;
}

// ------------------------------------------------------------------------------------------------
static void rgbe_to_float(const uint8_t* rgbe, float* out) {
  if (rgbe[3] == 0) { out[0] = out[1] = out[2] = 0.0f; return; }
  float f = std::ldexp(1.0f, (int)rgbe[3] - (128 + 8));
  out[0] = (rgbe[0] + 0.5f) * f;
  out[1] = (rgbe[1] + 0.5f) * f;
  out[2] = (rgbe[2] + 0.5f) * f;
}

static std::vector<float> load_rgbe(const std::string& data, int& w, int& h) {
  size_t pos = 0;
  auto getline = [&]() {
    size_t e = data.find('\n', pos);
    if (e == std::string::npos) throw std::runtime_error("HDR: truncated header");
    std::string l = data.substr(pos, e - pos);
    pos = e + 1;
    return l;
  };
  std::string first = getline();
  if (first.rfind("#?", 0) != 0) throw std::runtime_error("HDR: bad magic");
  while (true) {
    std::string l = getline();
    if (l.empty()) break;
    if (l.rfind("FORMAT=", 0) == 0 && l.find("32-bit_rle_rgbe") == std::string::npos)
      throw std::runtime_error("HDR: unsupported format " + l);
  }
  std::string res = getline();
  char ya[3], xa[3];
  if (sscanf(res.c_str(), "%2s %d %2s %d", ya, &h, xa, &w) != 4 || std::string(ya) != "-Y" || std::string(xa) != "+X")
    throw std::runtime_error("HDR: unsupported orientation '" + res + "'");
  std::vector<float> img((size_t)w * h * 3);
  const uint8_t* p = reinterpret_cast<const uint8_t*>(data.data()) + pos;
  const uint8_t* end = reinterpret_cast<const uint8_t*>(data.data()) + data.size();
  std::vector<uint8_t> line((size_t)w * 4);
  for (int y = 0; y < h; ++y) {
    if (p + 4 > end) throw std::runtime_error("HDR: truncated data");
    bool rle = w >= 8 && w < 32768 && p[0] == 2 && p[1] == 2 && ((p[2] << 8) | p[3]) == w && !(p[2] & 0x80);
    if (rle) {
      p += 4;
      for (int c = 0; c < 4; ++c) {
        int x = 0;
        while (x < w) {
          if (p >= end) throw std::runtime_error("HDR: truncated RLE");
          int cnt = *p++;
          if (cnt > 128) {
            cnt -= 128;
            if (x + cnt > w || p >= end) throw std::runtime_error("HDR: bad RLE");
            uint8_t val = *p++;
            for (int i = 0; i < cnt; ++i) line[(x++) * 4 + c] = val;
          } else {
            if (cnt == 0 || x + cnt > w || p + cnt > end) throw std::runtime_error("HDR: bad RLE");
            for (int i = 0; i < cnt; ++i) line[(x++) * 4 + c] = *p++;
          }
        }
      }
    } else {
      if (p + (size_t)w * 4 > end) throw std::runtime_error("HDR: truncated data");
      std::memcpy(line.data(), p, (size_t)w * 4);
      p += (size_t)w * 4;
    }
    for (int x = 0; x < w; ++x) rgbe_to_float(&line[x * 4], &img[((size_t)y * w + x) * 3]);
  }
  return img;
}

static std::vector<float> load_pfm(const std::string& data, int& w, int& h) {
  std::istringstream ss(data);
  std::string magic;
  float scale;
  ss >> magic >> w >> h >> scale;
  ss.get();
  int ch = magic == "PF" ? 3 : (magic == "Pf" ? 1 : 0);
  if (!ch) throw std::runtime_error("PFM: bad magic");
  size_t off = (size_t)ss.tellg();
  size_t n = (size_t)w * h * ch;
  if (data.size() < off + n * 4) throw std::runtime_error("PFM: truncated");
  std::vector<float> raw(n);
  std::memcpy(raw.data(), data.data() + off, n * 4);
  if (scale > 0) {  // big endian
    for (auto& f : raw) {
      uint32_t u;
      std::memcpy(&u, &f, 4);
      u = __builtin_bswap32(u);
      std::memcpy(&f, &u, 4);
    }
  }
  std::vector<float> img((size_t)w * h * 3);
  for (int y = 0; y < h; ++y)  // PFM is stored bottom-to-top
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c)
        img[((size_t)y * w + x) * 3 + c] = raw[((size_t)(h - 1 - y) * w + x) * ch + (ch == 3 ? c : 0)];
  return img;
}

std::vector<float> load_hdr_image(const std::string& path, int& w, int& h) {
  std::string data = read_file(path);
  if (data.size() >= 2 && data[0] == 'P' && (data[1] == 'F' || data[1] == 'f')) return load_pfm(data, w, h);
  return load_rgbe(data, w, h);
}

}  // namespace pt
