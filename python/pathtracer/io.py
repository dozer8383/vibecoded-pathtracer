"""Image and asset I/O helpers (PIL for LDR formats, C++ loaders for HDR/OBJ)."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from . import _pathtracer as _core


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def load_image(path: str) -> np.ndarray:
    """Load an image as an array: uint8 for 8-bit formats, float32 for HDR/PFM/16-bit."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".hdr", ".pfm"):
        return _core.load_hdr(path)
    if ext == ".npy":
        return np.load(path)
    if ext == ".exr":
        try:
            import imageio.v3 as iio  # optional
            return np.asarray(iio.imread(path), np.float32)
        except ImportError as e:
            raise RuntimeError("EXR loading needs `imageio` with an EXR plugin; convert to .hdr instead") from e
    from PIL import Image
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I", "F"):
        a = np.asarray(im, np.float32)
        return a / (65535.0 if im.mode.startswith("I") else 1.0)
    if im.mode not in ("L", "LA", "RGB", "RGBA"):
        im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
    return np.asarray(im, np.uint8)


def _write_hdr(path: str, rgb: np.ndarray) -> None:
    rgb = np.asarray(rgb[..., :3], np.float32)
    h, w, _ = rgb.shape
    m = rgb.max(axis=2)
    e = np.zeros_like(m, dtype=np.int32)
    mant, e = np.frexp(m)
    scale = np.where(m > 1e-32, mant * 256.0 / np.maximum(m, 1e-32), 0.0)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = np.clip(rgb * scale[..., None], 0, 255).astype(np.uint8)
    out[..., 3] = np.where(m > 1e-32, e + 128, 0).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {h} +X {w}\n".encode())
        f.write(out.tobytes())


def _write_pfm(path: str, rgb: np.ndarray) -> None:
    rgb = np.ascontiguousarray(np.asarray(rgb[..., :3], "<f4")[::-1])
    h, w, _ = rgb.shape
    with open(path, "wb") as f:
        f.write(f"PF\n{w} {h}\n-1.0\n".encode())
        f.write(rgb.tobytes())


def save_image(path: str, image: np.ndarray) -> None:
    """Save uint8 (LDR) or float32 (HDR) images. Format from the extension:
    .png/.jpg/.bmp/.tga/.webp (8-bit), .hdr (RGBE), .pfm, .npy (raw float)."""
    ext = os.path.splitext(path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if ext == ".hdr":
        return _write_hdr(path, image)
    if ext == ".pfm":
        return _write_pfm(path, image)
    if ext == ".npy":
        return np.save(path, image)
    from PIL import Image
    a = np.asarray(image)
    if a.dtype != np.uint8:
        raise ValueError("8-bit formats need a uint8 image (use Renderer.ldr())")
    if ext in (".jpg", ".jpeg") and a.shape[-1] == 4:
        a = a[..., :3]
    Image.fromarray(a).save(path)


class TextureCache:
    """Avoids uploading the same file twice. Holds no reference to the renderer (no ref cycle)."""

    def __init__(self):
        self.cache: dict[tuple[str, bool], int] = {}

    def get(self, renderer, path: str, srgb: bool = True) -> Optional[int]:
        if not path:
            return None
        key = (os.path.abspath(path), srgb)
        if key not in self.cache:
            if not os.path.exists(path):
                print(f"[pathtracer] warning: texture not found: {path}")
                return None
            img = load_image(path)
            if img.dtype != np.uint8:
                img = np.asarray(img, np.float32)
            self.cache[key] = renderer.add_texture(np.ascontiguousarray(img), srgb=srgb)
        return self.cache[key]
