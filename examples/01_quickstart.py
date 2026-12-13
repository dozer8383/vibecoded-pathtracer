"""Minimal example: build a scene from Python, render, save."""
import os

import pathtracer as pt

OUT = os.path.join(os.path.dirname(__file__), "out")

r = pt.Renderer(1280, 720)
r.configure(max_depth=10, denoise=True, tonemap="agx")

# materials: kwargs or pt.Material objects
floor = r.add_material(base_color=(0.55, 0.55, 0.55), roughness=0.7)
copper = r.add_material(base_color=(0.95, 0.64, 0.54), metallic=1.0, roughness=0.25)
glass = r.add_material(base_color=(1, 1, 1), transmission=1.0, roughness=0.0, ior=1.5)
lamp = r.add_material(base_color=(0, 0, 0), emission=(1.0, 0.8, 0.6), emission_strength=25.0)

# objects (meshes are uploaded once; analytic spheres are cheap to move)
r.add_object(pt.shapes.plane(40), floor)
teapot_like = r.add_object(pt.shapes.torus(0.8, 0.3), copper, pt.compose(pt.translate(-1.2, 0.3, 0), pt.rotate_x(15)))
ball = r.add_sphere((1.3, 0.8, 0.2), 0.8, glass)
light = r.add_sphere((0, 4, 2), 0.5, lamp)

# lighting & camera
r.set_environment(color=(0.25, 0.35, 0.6), strength=0.4)
r.look_at((0, 2.2, 6), (0, 0.6, 0), fov=40)

r.render(512)
r.save(os.path.join(OUT, "quickstart.png"))
r.save(os.path.join(OUT, "quickstart.hdr"))  # linear HDR
print("rendered", r.stats)

# edit the scene: accumulation restarts automatically
ball.transform = pt.translate(1.3, 0.8, 1.5)
teapot_like.material = r.add_material(base_color=(0.1, 0.6, 0.2), roughness=0.4, clearcoat=1.0)
light.remove()
r.set_sun(direction=(-0.5, 0.6, 0.4), intensity=4.0)
r.render(512)
r.save(os.path.join(OUT, "quickstart_edited.png"))
print("rendered", r.stats)
