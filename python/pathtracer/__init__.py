"""pathtracer: GPU path tracer (NVIDIA OptiX, hardware RT cores) controlled from Python.

The rendering core is a separate C++/CUDA library (libptcore.so); this package is a thin layer:

    import pathtracer as pt
    r = pt.Renderer(1280, 720)
    red = r.add_material(base_color=(0.8, 0.1, 0.1), roughness=0.3)
    ball = r.add_object(pt.shapes.uv_sphere(1.0), red, pt.translate(0, 1, 0))
    r.look_at((0, 2, 6), (0, 1, 0))
    r.render(256)
    r.save("out.png")
"""
from __future__ import annotations

import os
from typing import Iterable, Optional, Sequence, Union

import numpy as np

from . import _pathtracer as _core
from . import io, scenes, shapes, transforms
from ._pathtracer import Camera, Environment, Material, Settings, Stats, Sun, ToneMap, load_hdr, load_obj
from .io import load_image, save_image
from .shapes import Mesh
from .transforms import compose, identity, look_at, rotate, rotate_x, rotate_y, rotate_z, scale, translate

HAVE_VIEWER = bool(getattr(_core, "HAVE_VIEWER", False))
if HAVE_VIEWER:
    from ._pathtracer import Viewer  # noqa: F401

__all__ = [
    "Renderer", "Object", "Material", "Camera", "Settings", "Environment", "Sun", "Stats", "ToneMap", "Mesh",
    "shapes", "scenes", "transforms", "io", "translate", "rotate", "rotate_x", "rotate_y", "rotate_z", "scale", "compose",
    "identity", "look_at", "load_image", "save_image", "load_obj", "load_hdr", "HAVE_VIEWER", "Viewer",
]

_f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)  # noqa: E731
_u32 = lambda a: np.ascontiguousarray(a, dtype=np.uint32)  # noqa: E731


class Object:
    """Handle to one instance in the scene."""

    __slots__ = ("renderer", "id", "geometry", "_transform", "_material", "_visible", "owns_geometry")

    def __init__(self, renderer: "Renderer", instance_id: int, geometry: int, material: int, transform,
                 owns_geometry: bool):
        self.renderer = renderer
        self.id = instance_id
        self.geometry = geometry
        self._material = material
        self._transform = np.asarray(transform, np.float32) if transform is not None else identity()
        self._visible = True
        self.owns_geometry = owns_geometry

    @property
    def alive(self) -> bool:
        return self.renderer.instance_alive(self.id)

    @property
    def transform(self) -> np.ndarray:
        return self._transform.copy()

    @transform.setter
    def transform(self, m) -> None:
        m = np.asarray(m, np.float32)
        if m.shape == (3, 4):
            m = np.vstack([m, [0, 0, 0, 1]]).astype(np.float32)
        self._transform = m
        self.renderer.set_instance_transform(self.id, transforms.as_3x4(m))

    @property
    def material(self) -> int:
        return self._material

    @material.setter
    def material(self, m: Union[int, Material]) -> None:
        mid = self.renderer._material_id(m)
        self._material = mid
        self.renderer.set_instance_material(self.id, mid)

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, v: bool) -> None:
        self._visible = bool(v)
        self.renderer.set_instance_visible(self.id, self._visible)

    def remove(self) -> None:
        """Remove from the scene (and free its geometry if it was created just for this object)."""
        if not self.alive:
            return
        if self.owns_geometry:
            self.renderer.remove_geometry(self.geometry)
        else:
            self.renderer.remove_instance(self.id)

    def __repr__(self) -> str:
        return f"Object(id={self.id}, geometry={self.geometry}, material={self._material}, alive={self.alive})"


class Renderer(_core.Renderer):
    """Path tracer with scene management. All core methods (add_mesh, add_instance, ...) are available;
    this class adds numpy conversion and convenience helpers."""

    def __init__(self, width: int = 1280, height: int = 720, device: int = 0, **settings):
        super().__init__(width, height, device)
        self._textures = io.TextureCache()
        self.configure(**settings)

    # ---- configuration ------------------------------------------------------------------------
    def configure(self, **kw) -> "Renderer":
        """Set render settings by name, e.g. configure(max_depth=12, denoise=True, tonemap="aces")."""
        s = self.settings
        for k, v in kw.items():
            if k == "tonemap" and isinstance(v, str):
                v = {"clamp": ToneMap.Clamp, "none": ToneMap.Clamp, "reinhard": ToneMap.Reinhard,
                     "aces": ToneMap.ACES, "agx": ToneMap.AgX}[v.lower()]
            if not hasattr(s, k):
                raise AttributeError(f"unknown setting '{k}'")
            setattr(s, k, v)
        return self

    def look_at(self, position, target, up=(0, 1, 0), fov: Optional[float] = None,
                aperture: Optional[float] = None, focus_distance: Optional[float] = None) -> "Renderer":
        c = self.camera
        c.position, c.target, c.up = position, target, up
        if fov is not None:
            c.fov_y = fov
        if aperture is not None:
            c.aperture = aperture
        if focus_distance is not None:
            c.focus_distance = focus_distance
        return self

    # ---- materials ----------------------------------------------------------------------------
    def add_material(self, material: Optional[Material] = None, **kw) -> int:
        """add_material(Material(...)) or add_material(base_color=..., roughness=...). Texture fields may be
        given as file paths (e.g. base_color_texture="wood.png")."""
        m = material.copy() if material is not None else Material()
        for k, v in kw.items():
            setattr(m, k, self._texture_arg(k, v))
        return super().add_material(m)

    def update_material(self, material_id: int, **kw) -> None:
        """Change some fields of an existing material."""
        m = self.get_material(material_id)
        for k, v in kw.items():
            setattr(m, k, self._texture_arg(k, v))
        self.set_material(material_id, m)

    def _texture_arg(self, key, value):
        if key.endswith("_texture") and isinstance(value, (str, os.PathLike)):
            srgb = key in ("base_color_texture", "emission_texture")
            tid = self._textures.get(self, os.fspath(value), srgb)
            return -1 if tid is None else tid
        return value

    def _material_id(self, m) -> int:
        if m is None:
            return 0
        if isinstance(m, Material):
            return self.add_material(m)
        return int(m)

    def load_texture(self, path_or_array, srgb: bool = True) -> int:
        if isinstance(path_or_array, (str, os.PathLike)):
            return self._textures.get(self, os.fspath(path_or_array), srgb)
        a = np.asarray(path_or_array)
        if a.dtype != np.uint8:
            a = a.astype(np.float32)
        return self.add_texture(np.ascontiguousarray(a), srgb=srgb)

    # ---- geometry -----------------------------------------------------------------------------
    def add_mesh(self, positions, indices=None, normals=None, uvs=None, prim_materials=None) -> int:
        """add_mesh(Mesh) or add_mesh(positions (N,3), indices (M,3), normals=None, uvs=None, prim_materials=None).
        Returns a geometry id that can be instanced any number of times."""
        if isinstance(positions, Mesh):
            m = positions
            positions, indices, normals, uvs = m.positions, m.indices, m.normals, m.uvs
            prim_materials = m.material_ids if prim_materials is None else prim_materials
        return super().add_mesh(_f32(positions).reshape(-1, 3), _u32(indices).reshape(-1, 3),
                                None if normals is None else _f32(normals).reshape(-1, 3),
                                None if uvs is None else _f32(uvs).reshape(-1, 2),
                                None if prim_materials is None else _u32(prim_materials).reshape(-1))

    def add_spheres(self, centers, radii=None, prim_materials=None) -> int:
        """add_spheres(xyzr (N,4)) or add_spheres(centers (N,3), radii (N,) or scalar)."""
        c = np.asarray(centers, np.float32)
        if radii is not None:
            c = c.reshape(-1, 3)
            r = np.broadcast_to(np.asarray(radii, np.float32).reshape(-1), (len(c),))
            c = np.concatenate([c, r[:, None]], 1)
        return super().add_spheres(_f32(c).reshape(-1, 4),
                                   None if prim_materials is None else _u32(prim_materials).reshape(-1))

    def add_instance(self, geometry: int, material=0, transform=None) -> int:
        return super().add_instance(geometry, self._material_id(material),
                                    None if transform is None else transforms.as_3x4(transform))

    def set_instance_transform(self, id: int, transform) -> None:
        super().set_instance_transform(id, transforms.as_3x4(transform))

    def add_object(self, geometry: Union[int, Mesh], material: Union[int, Material, None] = 0,
                   transform=None) -> Object:
        """Add an object. `geometry` is a Mesh (uploaded for this object) or an existing geometry id
        (instanced, e.g. many copies of one mesh)."""
        owns = isinstance(geometry, Mesh)
        gid = self.add_mesh(geometry) if owns else int(geometry)
        mid = self._material_id(material)
        iid = self.add_instance(gid, mid, transform)
        return Object(self, iid, gid, mid, transform, owns)

    def add_sphere(self, center, radius: float, material: Union[int, Material, None] = 0) -> Object:
        """Single analytic sphere as an object (moving it later only rebuilds the instance BVH)."""
        gid = self.add_spheres(np.array([[0, 0, 0, radius]], np.float32))
        mid = self._material_id(material)
        xf = translate(*center)
        return Object(self, self.add_instance(gid, mid, xf), gid, mid, xf, True)

    def load_obj(self, path: str, transform=None, material: Union[int, Material, None] = None,
                 flip_v: bool = False) -> Object:
        """Load a Wavefront OBJ. MTL materials are converted to the principled material unless `material`
        overrides them."""
        d = load_obj(path)
        if d["positions"] is None or d["indices"] is None:
            raise ValueError(f"{path}: no geometry")
        uvs = d["uvs"]
        if uvs is not None and flip_v:
            uvs = uvs.copy()
            uvs[:, 1] = 1 - uvs[:, 1]
        prim_mats = None
        mat = 0 if material is None else self._material_id(material)
        if material is None and d["materials"] and d["material_ids"] is not None:
            ids = [self.add_material(self._convert_mtl(m)) for m in d["materials"]]
            prim_mats = np.asarray(ids, np.uint32)[d["material_ids"].reshape(-1)]
        normals = d["normals"]
        if normals is not None and not np.any(np.linalg.norm(normals, axis=1) > 0):
            normals = None
        gid = self.add_mesh(d["positions"], d["indices"], normals, uvs, prim_mats)
        iid = self.add_instance(gid, mat, transform)
        return Object(self, iid, gid, mat, transform, True)

    def _convert_mtl(self, m: dict) -> Material:
        out = Material()
        kd, ks = np.array(m["kd"]), np.array(m["ks"])
        out.base_color = tuple(kd)
        if m["pr"] >= 0:
            out.roughness = m["pr"]
        else:
            out.roughness = float(np.clip(np.sqrt(2.0 / (m["ns"] + 2.0)), 0.0, 1.0)) if m["ns"] > 0 else 0.8
        if m["pm"] >= 0:
            out.metallic = m["pm"]
        elif m["illum"] == 3 or (ks.max() > 0.5 and kd.max() < 0.05):
            out.metallic, out.base_color = 1.0, tuple(np.maximum(ks, kd))
        out.ior = m["ni"] if m["ni"] > 1.0 else 1.5
        if m["d"] < 1.0 or m["illum"] in (4, 6, 7, 9):
            out.transmission = 1.0 - m["d"] if m["d"] < 1.0 else 1.0
        ke = np.array(m["ke"])
        if ke.max() > 0:
            out.emission = tuple(ke)
        for key, attr, srgb in (("map_kd", "base_color_texture", True), ("map_ke", "emission_texture", True),
                                ("map_bump", "normal_texture", False)):
            if m[key]:
                tid = self._textures.get(self, m[key], srgb)
                if tid is not None:
                    setattr(out, attr, tid)
                    if attr == "base_color_texture":
                        out.base_color = (1.0, 1.0, 1.0)
                    if attr == "emission_texture" and ke.max() == 0:
                        out.emission = (1.0, 1.0, 1.0)
        return out

    # ---- lighting -----------------------------------------------------------------------------
    def set_environment(self, image=None, strength: float = 1.0, rotation: float = 0.0, color=None) -> None:
        """Environment from an HDR file / array (equirectangular), or a constant color (`color=`)."""
        if image is not None:
            img = load_image(os.fspath(image)) if isinstance(image, (str, os.PathLike)) else np.asarray(image)
            if img.dtype == np.uint8:
                img = io.srgb_to_linear(img.astype(np.float32) / 255.0)
            img = np.asarray(img, np.float32)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, axis=2)
            self.set_environment_map(np.ascontiguousarray(img[..., :3] if img.shape[2] > 3 else img))
            self.environment.color = (1.0, 1.0, 1.0) if color is None else color
        else:
            self.clear_environment_map()
            self.environment.color = (0.0, 0.0, 0.0) if color is None else color
        self.environment.strength = strength
        self.environment.rotation = rotation

    def set_sun(self, direction=(0.3, 1.0, 0.2), intensity: float = 5.0, color=(1.0, 0.95, 0.9),
                angular_diameter: float = 0.53, enabled: bool = True) -> None:
        s = self.sun
        s.direction, s.intensity, s.color, s.angular_diameter, s.enabled = (direction, intensity, color,
                                                                             angular_diameter, enabled)

    # ---- rendering ----------------------------------------------------------------------------
    def render_progressive(self, total_spp: int, chunk: int = 16, callback=None) -> None:
        """Render in chunks (interruptible with Ctrl-C). callback(renderer, spp_done) after each chunk."""
        target = self.sample_count + total_spp
        while self.sample_count < target:
            n = min(chunk, target - self.sample_count)
            self.render(n)
            if callback:
                callback(self, self.sample_count)

    def image(self, denoise: Optional[bool] = None, hdr: bool = False) -> np.ndarray:
        """Current image: uint8 RGBA (tone mapped) or float32 RGBA linear HDR if hdr=True."""
        return self.color(denoise) if hdr else self.ldr(denoise)

    def save(self, path: str, denoise: Optional[bool] = None) -> None:
        """Save the current image; .hdr/.pfm/.npy store linear HDR, other formats the tone mapped image."""
        ext = os.path.splitext(path)[1].lower()
        save_image(path, self.color(denoise) if ext in (".hdr", ".pfm", ".npy") else self.ldr(denoise))

    def show(self, spp_per_frame: int = 1, title: str = "pathtracer", callback=None, max_samples: int = 0,
             move_speed: Optional[float] = None) -> None:
        """Open an interactive window. callback(viewer, renderer) runs every frame (animate the scene there).
        Controls: LMB orbit, RMB pan, wheel zoom, WASD/QE fly (Shift fast), N denoise, P save png, Esc quit."""
        if not HAVE_VIEWER:
            raise RuntimeError("module was built without the GLFW viewer")
        v = Viewer(self, title)
        v.max_samples = max_samples
        if move_speed is None:
            c = np.asarray(self.camera.position) - np.asarray(self.camera.target)
            move_speed = max(float(np.linalg.norm(c)) * 0.5, 0.1)
        v.move_speed = move_speed
        shot = 0
        while v.frame(spp_per_frame):
            if v.key_pressed("n"):
                self.settings.denoise = not self.settings.denoise
            if v.key_pressed("p"):
                name = f"screenshot_{shot:03d}.png"
                self.save(name)
                print(f"[pathtracer] saved {name} ({self.sample_count} spp)")
                shot += 1
            if callback is not None:
                callback(v, self)
