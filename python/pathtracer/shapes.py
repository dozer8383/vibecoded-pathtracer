"""Procedural mesh generators. All return a `Mesh` (float32 positions/normals/uvs, uint32 indices)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Mesh:
    positions: np.ndarray                  # (N, 3) float32
    indices: np.ndarray                    # (M, 3) uint32
    normals: Optional[np.ndarray] = None   # (N, 3) float32
    uvs: Optional[np.ndarray] = None       # (N, 2) float32
    material_ids: Optional[np.ndarray] = None  # (M,) uint32 renderer material ids (per triangle)

    def transformed(self, m) -> "Mesh":
        """Bake a 4x4 transform into a copy of the mesh."""
        m = np.asarray(m, dtype=np.float64)
        p = self.positions @ m[:3, :3].T + m[:3, 3]
        n = None
        if self.normals is not None:
            n = self.normals @ np.linalg.inv(m[:3, :3])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
        return Mesh(p.astype(np.float32), self.indices.copy(), None if n is None else n.astype(np.float32),
                    None if self.uvs is None else self.uvs.copy(),
                    None if self.material_ids is None else self.material_ids.copy())

    @staticmethod
    def merge(*meshes: "Mesh") -> "Mesh":
        p, i, n, uv, mid = [], [], [], [], []
        off = 0
        has_n = all(m.normals is not None for m in meshes)
        has_uv = all(m.uvs is not None for m in meshes)
        has_m = all(m.material_ids is not None for m in meshes)
        for m in meshes:
            p.append(m.positions)
            i.append(m.indices + off)
            off += len(m.positions)
            if has_n: n.append(m.normals)
            if has_uv: uv.append(m.uvs)
            if has_m: mid.append(m.material_ids)
        return Mesh(np.concatenate(p).astype(np.float32), np.concatenate(i).astype(np.uint32),
                    np.concatenate(n).astype(np.float32) if has_n else None,
                    np.concatenate(uv).astype(np.float32) if has_uv else None,
                    np.concatenate(mid).astype(np.uint32) if has_m else None)


def _mk(p, i, n=None, uv=None) -> Mesh:
    return Mesh(np.ascontiguousarray(p, np.float32), np.ascontiguousarray(i, np.uint32),
                None if n is None else np.ascontiguousarray(n, np.float32),
                None if uv is None else np.ascontiguousarray(uv, np.float32))


def compute_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals."""
    p = positions.astype(np.float64)
    t = indices.astype(np.int64)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    return n.astype(np.float32)


def quad(width: float = 1.0, height: float = 1.0) -> Mesh:
    """XZ-plane rectangle centered at the origin, facing +Y."""
    w, h = width / 2, height / 2
    p = [[-w, 0, -h], [w, 0, -h], [w, 0, h], [-w, 0, h]]
    n = [[0, 1, 0]] * 4
    uv = [[0, 1], [1, 1], [1, 0], [0, 0]]
    return _mk(p, [[0, 2, 1], [0, 3, 2]], n, uv)


def plane(size: float = 10.0) -> Mesh:
    return quad(size, size)


def disk(radius: float = 1.0, segments: int = 64) -> Mesh:
    """XZ-plane disk facing +Y."""
    a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    p = np.concatenate([[[0, 0, 0]], np.stack([np.cos(a) * radius, np.zeros_like(a), np.sin(a) * radius], 1)])
    i = [[0, 1 + (k + 1) % segments, 1 + k] for k in range(segments)]
    uv = np.concatenate([[[0.5, 0.5]], np.stack([0.5 + 0.5 * np.cos(a), 0.5 + 0.5 * np.sin(a)], 1)])
    return _mk(p, i, np.tile([0, 1, 0], (segments + 1, 1)), uv)


def box(size=(1.0, 1.0, 1.0)) -> Mesh:
    """Axis-aligned box centered at the origin with flat normals."""
    sx, sy, sz = (np.broadcast_to(np.asarray(size, np.float64), 3) / 2)
    faces = [((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
             ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))]
    p, n, uv, idx = [], [], [], []
    ext = np.array([sx, sy, sz])
    for k, (nn, u, v) in enumerate(faces):
        nn, u, v = (np.array(x, np.float64) for x in (nn, u, v))
        c = nn * ext
        du, dv = u * ext, v * ext
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p.append(c + a * du + b * dv)
            n.append(nn)
            uv.append(((a + 1) / 2, (b + 1) / 2))
        o = 4 * k
        idx += [[o, o + 1, o + 2], [o, o + 2, o + 3]]
    return _mk(p, idx, n, uv)


def uv_sphere(radius: float = 1.0, segments: int = 64, rings: int = 32) -> Mesh:
    th = np.linspace(0, np.pi, rings + 1)
    ph = np.linspace(0, 2 * np.pi, segments + 1)
    T, P = np.meshgrid(th, ph, indexing="ij")
    n = np.stack([np.sin(T) * np.sin(P), np.cos(T), -np.sin(T) * np.cos(P)], -1).reshape(-1, 3)
    uv = np.stack([P / (2 * np.pi), 1 - T / np.pi], -1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(rings), np.arange(segments), indexing="ij")
    a = (i * (segments + 1) + j).ravel()
    b = a + segments + 1
    idx = np.concatenate([np.stack([a, a + 1, b], 1), np.stack([a + 1, b + 1, b], 1)])
    return _mk(n * radius, idx, n, uv)


def cylinder(radius: float = 0.5, height: float = 1.0, segments: int = 64, caps: bool = True) -> Mesh:
    """Y-axis cylinder from y=0 to y=height."""
    a = np.linspace(0, 2 * np.pi, segments + 1)
    x, z = np.sin(a), -np.cos(a)
    p = np.concatenate([np.stack([x * radius, np.zeros_like(a), z * radius], 1),
                        np.stack([x * radius, np.full_like(a, height), z * radius], 1)])
    n = np.concatenate([np.stack([x, 0 * a, z], 1)] * 2)
    uv = np.concatenate([np.stack([a / (2 * np.pi), 0 * a], 1), np.stack([a / (2 * np.pi), 0 * a + 1], 1)])
    k = np.arange(segments)
    m = segments + 1
    idx = np.concatenate([np.stack([k, k + m, k + 1], 1), np.stack([k + 1, k + m, k + 1 + m], 1)])
    side = _mk(p, idx, n, uv)
    if not caps:
        return side
    bottom = disk(radius, segments).transformed(np.diag([1, -1, 1, 1]))
    bottom.indices = bottom.indices[:, ::-1].copy()
    top = disk(radius, segments)
    top.positions[:, 1] += height
    return Mesh.merge(side, bottom, top)


def torus(major: float = 1.0, minor: float = 0.3, segments: int = 96, sides: int = 48) -> Mesh:
    u = np.linspace(0, 2 * np.pi, segments + 1)
    v = np.linspace(0, 2 * np.pi, sides + 1)
    U, V = np.meshgrid(u, v, indexing="ij")
    c = np.stack([np.cos(U), np.zeros_like(U), np.sin(U)], -1)
    n = np.stack([np.cos(V) * np.cos(U), np.sin(V), np.cos(V) * np.sin(U)], -1)
    p = c * major + n * minor
    uv = np.stack([U / (2 * np.pi), V / (2 * np.pi)], -1)
    i, j = np.meshgrid(np.arange(segments), np.arange(sides), indexing="ij")
    a = (i * (sides + 1) + j).ravel()
    b = a + sides + 1
    idx = np.concatenate([np.stack([a, a + 1, b], 1), np.stack([a + 1, b + 1, b], 1)])
    return _mk(p.reshape(-1, 3), idx, n.reshape(-1, 3), uv.reshape(-1, 2))


def icosphere(radius: float = 1.0, subdivisions: int = 3) -> Mesh:
    t = (1 + 5 ** 0.5) / 2
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
         [8, 6, 7], [9, 8, 1]]
    verts = [np.array(x, np.float64) / np.linalg.norm(x) for x in v]
    for _ in range(subdivisions):
        cache = {}
        nf = []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    n = np.array(verts)
    return _mk(n * radius, f, n)
