"""Throughput benchmark: Mpaths/s for several scenes and renderer configurations."""
import argparse
import time

import numpy as np

import pathtracer as pt


def heavy_mesh_scene(r):
    """~2M triangles of instanced high-res meshes with mixed materials."""
    pt.scenes.material_showcase(r)
    knot = r.add_mesh(pt.shapes.torus(0.6, 0.2, 1024, 256))  # 524k tris
    mats = [r.add_material(base_color=(0.8, 0.3, 0.1), roughness=0.3),
            r.add_material(base_color=(1, 1, 1), transmission=1.0, roughness=0.05),
            r.add_material(base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.2)]
    for i in range(4):
        r.add_object(knot, mats[i % 3], pt.compose(pt.translate(-4.5 + 3 * i, 0.6, 3.0), pt.rotate_x(70)))


SCENES = {
    "cornell": pt.scenes.cornell_box,
    "showcase": pt.scenes.material_showcase,
    "spheres20k": pt.scenes.sphere_field,
    "heavy_mesh": heavy_mesh_scene,
}


def bench(scene, w, h, spp, **settings):
    r = pt.Renderer(w, h, **settings)
    SCENES[scene](r)
    r.render(4)  # warm-up (builds acceleration structures)
    r.reset()
    t = time.perf_counter()
    r.render(spp)
    dt = time.perf_counter() - t
    return w * h * spp / dt / 1e6, dt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--spp", type=int, default=128)
    ap.add_argument("--scenes", nargs="*", default=list(SCENES))
    a = ap.parse_args()
    configs = [
        ("default (SER, auto batching)", dict()),
        ("SER, 1 spp/launch", dict(samples_per_launch=1)),
        ("no SER, auto batching", dict(ser=False)),
    ]
    print(f"{a.width}x{a.height}, {a.spp} spp, max_depth=8")
    for s in a.scenes:
        for name, cfg in configs:
            mps, dt = bench(s, a.width, a.height, a.spp, **cfg)
            print(f"  {s:12s} {name:30s} {mps:8.1f} Mpaths/s  ({dt:.2f}s)")
