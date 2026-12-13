"""Load an OBJ model (with MTL materials/textures), auto-frame it, render or view interactively.

usage: python 06_load_obj.py model.obj [--env sky.hdr] [--spp 512] [--out render.png] [--view]
"""
import argparse
import os

import numpy as np

import pathtracer as pt

ap = argparse.ArgumentParser()
ap.add_argument("obj")
ap.add_argument("--env", help="equirectangular .hdr/.pfm/.png environment")
ap.add_argument("--spp", type=int, default=512)
ap.add_argument("--size", type=int, nargs=2, default=(1280, 720))
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out", "obj.png"))
ap.add_argument("--view", action="store_true", help="open the interactive viewer")
ap.add_argument("--flip-v", action="store_true")
a = ap.parse_args()

r = pt.Renderer(*a.size, denoise=True)
d = pt.load_obj(a.obj)  # parse once just to compute bounds
lo, hi = d["positions"].min(0), d["positions"].max(0)
center, extent = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
s = 2.0 / max(extent, 1e-6)  # normalize to ~2 units, rest on the floor
model = r.load_obj(a.obj, transform=pt.compose(pt.scale(s), pt.translate(-center[0], -lo[1], -center[2])),
                   flip_v=a.flip_v)
r.add_object(pt.shapes.plane(50), r.add_material(base_color=(0.5, 0.5, 0.5), roughness=0.6))
if a.env:
    r.set_environment(a.env)
else:
    r.set_environment(color=(0.55, 0.65, 0.85), strength=0.6)
    r.set_sun(direction=(0.4, 0.8, 0.5), intensity=3.5, angular_diameter=1.0)
h = (hi[1] - lo[1]) * s
r.look_at((1.6, h * 0.5 + 1.0, 2.6), (0, h * 0.45, 0), fov=40)
print(f"loaded {a.obj}: {len(d['indices'])} triangles, {r.num_materials - 2} materials")

if a.view:
    r.show()
else:
    r.render(a.spp)
    r.save(a.out)
    print("saved", a.out, r.stats)
