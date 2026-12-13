"""Offline animation: move objects / camera per frame and write a PNG sequence.

Make a video afterwards with:  ffmpeg -framerate 30 -i out/anim/%04d.png -pix_fmt yuv420p anim.mp4
"""
import math
import os

import pathtracer as pt

OUT = os.path.join(os.path.dirname(__file__), "out", "anim")
FRAMES, SPP = 90, 128

r = pt.Renderer(960, 540, denoise=True, max_depth=8)
objs = pt.scenes.material_showcase(r)
balls = [objs[f"sphere{i}"] for i in range(6)]
base = [b.transform for b in balls]

for f in range(FRAMES):
    t = f / FRAMES
    for i, (b, m) in enumerate(zip(balls, base)):
        b.transform = pt.translate(0, abs(math.sin(2 * math.pi * t + i * 0.7)) * 1.2, 0) @ m
    a = 2 * math.pi * t * 0.25
    r.look_at((10.5 * math.sin(a), 3.0, 10.5 * math.cos(a)), (0, 0.9, 0))
    r.render(SPP)  # scene/camera changed -> accumulation restarted automatically
    r.save(os.path.join(OUT, f"{f:04d}.png"))
    print(f"frame {f + 1}/{FRAMES}  {r.stats.last_render_ms:.0f} ms", end="\r")
print()
