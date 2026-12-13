"""Ready-made demo scenes. Each function populates a renderer and returns a dict of created objects."""
from __future__ import annotations

import numpy as np

from . import shapes
from .transforms import compose, rotate_x, rotate_y, rotate_z, scale, translate


def cornell_box(r, with_boxes: bool = True) -> dict:
    """Classic Cornell box spanning x,z in [-1, 1], y in [0, 2]; camera looking down -Z."""
    white = r.add_material(base_color=(0.73, 0.73, 0.73), roughness=1.0, specular=0.0)
    red = r.add_material(base_color=(0.65, 0.05, 0.05), roughness=1.0, specular=0.0)
    green = r.add_material(base_color=(0.12, 0.45, 0.15), roughness=1.0, specular=0.0)
    light = r.add_material(base_color=(0, 0, 0), emission=(1.0, 0.85, 0.6), emission_strength=15.0)
    wall = r.add_mesh(shapes.quad(2.0, 2.0))
    objs = {
        "floor": r.add_object(wall, white, translate(0, 0, 0)),
        "ceiling": r.add_object(wall, white, compose(translate(0, 2, 0), rotate_x(180))),
        "back": r.add_object(wall, white, compose(translate(0, 1, -1), rotate_x(90))),
        "left": r.add_object(wall, red, compose(translate(-1, 1, 0), rotate_z(-90))),
        "right": r.add_object(wall, green, compose(translate(1, 1, 0), rotate_z(90))),
        "light": r.add_object(shapes.quad(0.5, 0.4), light, compose(translate(0, 1.995, 0), rotate_x(180))),
    }
    if with_boxes:
        cube = r.add_mesh(shapes.box())
        objs["tall_box"] = r.add_object(cube, white, compose(translate(-0.33, 0.6, -0.3), rotate_y(17), scale(0.6, 1.2, 0.6)))
        objs["short_box"] = r.add_object(cube, white, compose(translate(0.33, 0.3, 0.3), rotate_y(-17), scale(0.6, 0.6, 0.6)))
    r.set_environment(None)
    r.look_at((0, 1, 3.9), (0, 1, 0), fov=40)
    return objs


def material_showcase(r) -> dict:
    """Row of spheres with different materials on a large floor, lit by sky + sun."""
    floor = r.add_material(base_color=(0.5, 0.5, 0.5), roughness=0.6)
    objs = {"floor": r.add_object(shapes.plane(60.0), floor)}
    mats = [
        dict(base_color=(0.9, 0.1, 0.1), roughness=0.5),                              # plastic
        dict(base_color=(1.0, 0.78, 0.34), metallic=1.0, roughness=0.15),             # gold
        dict(base_color=(1, 1, 1), transmission=1.0, roughness=0.0, ior=1.5),         # glass
        dict(base_color=(1, 1, 1), transmission=1.0, roughness=0.25, ior=1.5,
             attenuation_color=(0.2, 0.6, 0.9), attenuation_distance=0.5),             # frosted tinted glass
        dict(base_color=(0.95, 0.93, 0.88), metallic=1.0, roughness=0.45),            # brushed silver
        dict(base_color=(0.05, 0.2, 0.6), roughness=0.6, clearcoat=1.0, clearcoat_roughness=0.02),  # car paint
    ]
    n = len(mats)
    for i, m in enumerate(mats):
        x = (i - (n - 1) / 2) * 2.3
        objs[f"sphere{i}"] = r.add_sphere((x, 1.0, 0.0), 1.0, r.add_material(**m))
    r.set_environment(color=(0.45, 0.6, 0.9), strength=0.6)
    r.set_sun(direction=(-0.4, 0.7, 0.5), intensity=4.0, angular_diameter=2.0)
    r.look_at((0, 3.0, 10.5), (0, 0.9, 0), fov=40)
    return objs


def sphere_field(r, count: int = 20000, seed: int = 1) -> dict:
    """Many random spheres in ONE geometry with per-sphere materials (tests scalability)."""
    rng = np.random.default_rng(seed)
    palette = [r.add_material(base_color=tuple(rng.uniform(0.1, 0.9, 3)), roughness=float(rng.uniform(0.1, 0.8)))
               for _ in range(24)]
    palette += [r.add_material(base_color=tuple(rng.uniform(0.5, 1.0, 3)), metallic=1.0,
                               roughness=float(rng.uniform(0.0, 0.3))) for _ in range(8)]
    palette += [r.add_material(base_color=(1, 1, 1), transmission=1.0, roughness=0.0)]
    palette += [r.add_material(emission=tuple(rng.uniform(0.3, 1.0, 3)), emission_strength=8.0,
                               base_color=(0, 0, 0)) for _ in range(3)]
    side = 60.0
    xyz = np.column_stack([rng.uniform(-side, side, count), np.zeros(count), rng.uniform(-side, side, count)])
    rad = rng.uniform(0.15, 0.5, count)
    xyz[:, 1] = rad
    mats = np.asarray(palette, np.uint32)[rng.integers(0, len(palette), count)]
    geo = r.add_spheres(np.column_stack([xyz, rad]).astype(np.float32), prim_materials=mats)
    floor = r.add_material(base_color=(0.4, 0.4, 0.4), roughness=0.9)
    objs = {"spheres": r.add_object(geo, 0), "floor": r.add_object(shapes.plane(400.0), floor)}
    r.set_environment(color=(0.4, 0.55, 0.85), strength=0.5)
    r.set_sun(direction=(0.5, 0.35, 0.3), intensity=3.0)
    r.look_at((0, 4, 25), (0, 0.5, 0), fov=50)
    return objs
