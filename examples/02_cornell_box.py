"""Cornell box: noisy vs denoised vs converged, plus AOVs."""
import os
import time

import numpy as np

import pathtracer as pt

OUT = os.path.join(os.path.dirname(__file__), "out")

r = pt.Renderer(800, 800)
objs = pt.scenes.cornell_box(r)
# swap the short box for a glass sphere
objs["short_box"].remove()
r.add_sphere((0.35, 0.35, 0.3), 0.35, pt.Material(base_color=(1, 1, 1), transmission=1.0, roughness=0.0))

r.render(16)
r.save(os.path.join(OUT, "cornell_16spp.png"), denoise=False)
r.save(os.path.join(OUT, "cornell_16spp_denoised.png"), denoise=True)

t = time.perf_counter()
r.render(4096 - 16)
print(f"4096 spp in {time.perf_counter() - t:.2f}s  {r.stats}")
r.save(os.path.join(OUT, "cornell_4096spp.png"))

albedo = (np.clip(r.albedo()[..., :3], 0, 1) * 255).astype(np.uint8)
normal = ((r.normal()[..., :3] * 0.5 + 0.5) * 255).astype(np.uint8)
pt.save_image(os.path.join(OUT, "cornell_albedo.png"), albedo)
pt.save_image(os.path.join(OUT, "cornell_normal.png"), normal)
