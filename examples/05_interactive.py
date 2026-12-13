"""Interactive viewer with live scene editing from Python.

Controls: LMB orbit | RMB pan | wheel zoom | WASD/QE fly (Shift = fast)
          N toggle denoiser | P save screenshot | Esc quit
          SPACE drop a random sphere | BACKSPACE remove last | G toggle glass/gold on the big sphere
          1-4 tone mapper (clamp/reinhard/aces/agx) | +/- exposure | M toggle animation
"""
import math
import random

import pathtracer as pt

r = pt.Renderer(1280, 720)
objs = pt.scenes.material_showcase(r)
gold = r.add_material(base_color=(1.0, 0.78, 0.34), metallic=1.0, roughness=0.15)
glass = r.add_material(base_color=(1, 1, 1), transmission=1.0, roughness=0.0)
big = r.add_sphere((0, 3.4, -3), 1.4, glass)
dropped = []
state = {"animate": False, "glass": True}


def on_frame(v: "pt.Viewer", r: pt.Renderer):
    if v.key_pressed("space"):
        m = r.add_material(base_color=tuple(random.random() for _ in range(3)),
                           metallic=random.choice([0.0, 1.0]), roughness=random.random() * 0.6)
        dropped.append(r.add_sphere((random.uniform(-6, 6), 0.35, random.uniform(-1, 4)), 0.35, m))
    if v.key_pressed("backspace") and dropped:
        dropped.pop().remove()
    if v.key_pressed("g"):
        state["glass"] = not state["glass"]
        big.material = glass if state["glass"] else gold
    if v.key_pressed("m"):
        state["animate"] = not state["animate"]
    for k, tm in zip("1234", (pt.ToneMap.Clamp, pt.ToneMap.Reinhard, pt.ToneMap.ACES, pt.ToneMap.AgX)):
        if v.key_pressed(k):
            r.settings.tonemap = tm
    if v.key_pressed("="):
        r.settings.exposure += 0.5
    if v.key_pressed("-"):
        r.settings.exposure -= 0.5
    if state["animate"]:
        big.transform = pt.translate(3 * math.sin(v.time), 3.4, -3)


r.show(callback=on_frame)
