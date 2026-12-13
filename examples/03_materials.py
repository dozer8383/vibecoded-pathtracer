"""Material grid: roughness x metallic/transmission sweeps under an environment map.

usage: python 03_materials.py [env.hdr]
"""
import os
import sys

import pathtracer as pt

OUT = os.path.join(os.path.dirname(__file__), "out")

r = pt.Renderer(1600, 900, denoise=True)
r.add_object(pt.shapes.plane(80), r.add_material(base_color=(0.3, 0.3, 0.3), roughness=0.8))
if len(sys.argv) > 1:
    r.set_environment(sys.argv[1], strength=1.0)
else:
    r.set_environment(color=(0.5, 0.62, 0.85), strength=0.7)
    r.set_sun(direction=(-0.3, 0.6, 0.6), intensity=4.0, angular_diameter=1.5)

rows = [
    dict(base_color=(0.85, 0.1, 0.1)),                                   # dielectric
    dict(base_color=(0.95, 0.75, 0.35), metallic=1.0),                   # metal
    dict(base_color=(1.0, 1.0, 1.0), transmission=1.0,                   # glass with absorption
         attenuation_color=(0.9, 0.5, 0.2), attenuation_distance=0.8),
]
sphere = r.add_spheres([[0, 0, 0, 0.45]])  # one geometry, instanced 21 times
for j, base in enumerate(rows):
    for i in range(7):
        rough = i / 6
        m = r.add_material(roughness=rough, **base)
        r.add_object(sphere, m, pt.translate((i - 3) * 1.05, 0.45, (j - 1) * 1.1))

r.look_at((0, 4.2, 6.2), (0, 0.2, 0.15), fov=42)
r.render(1024)
r.save(os.path.join(OUT, "materials.png"))
print(r.stats)
