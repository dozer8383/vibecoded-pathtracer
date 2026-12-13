"""4x4 transform helpers (row-major, column vectors: p' = M @ p)."""
from __future__ import annotations

from functools import reduce

import numpy as np


def _v3(args):
    if len(args) == 1:
        a = np.asarray(args[0], dtype=np.float64).reshape(-1)
        return a if a.size == 3 else np.repeat(a[0], 3)
    return np.asarray(args, dtype=np.float64)


def identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def translate(*v) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[:3, 3] = _v3(v)
    return m


def scale(*v) -> np.ndarray:
    s = _v3(v)
    return np.diag([s[0], s[1], s[2], 1.0]).astype(np.float32)


def rotate(axis, degrees: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    t = np.radians(degrees)
    c, s = np.cos(t), np.sin(t)
    x, y, z = a
    r = np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                  [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                  [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = r
    return m


def rotate_x(deg: float) -> np.ndarray:
    return rotate((1, 0, 0), deg)


def rotate_y(deg: float) -> np.ndarray:
    return rotate((0, 1, 0), deg)


def rotate_z(deg: float) -> np.ndarray:
    return rotate((0, 0, 1), deg)


def compose(*mats) -> np.ndarray:
    """compose(A, B, C) == A @ B @ C (C is applied first)."""
    return reduce(lambda a, b: a @ b, [np.asarray(m, dtype=np.float32) for m in mats], identity())


def look_at(eye, target, up=(0, 1, 0)) -> np.ndarray:
    """Object transform that places an object at `eye` with its -Z axis pointing at `target`."""
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4, dtype=np.float32)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, eye
    return m


def as_3x4(m) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    if m.shape == (4, 4):
        m = m[:3]
    if m.shape != (3, 4):
        raise ValueError("transform must be 4x4 or 3x4")
    return np.ascontiguousarray(m)
