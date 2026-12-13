# pathtracer

### First, why
Because my dad's Claude usage had a lot left over.

## Vibe documentation:

100% vibecoded GPU path tracer for NVIDIA RTX cards (tuned for Ada / RTX 4070). It's built on OptiX 9.1 hardware ray tracing and controlled from Python.

    import pathtracer as pt
    r = pt.Renderer(1280, 720, denoise=True)
    gold = r.add_material(base_color=(1, .78, .34), metallic=1, roughness=.2)
    r.add_object(pt.shapes.plane(20), r.add_material(base_color=.5))
    ball = r.add_sphere((0, 1, 0), 1.0, gold)
    r.set_environment("sky.hdr")              # or color=(...), plus r.set_sun(...)
    r.look_at((0, 2, 6), (0, 1, 0), fov=40)
    r.render(512); r.save("out.png")
    ball.transform = pt.translate(1, 1, 0)    # edits restart accumulation automatically
    ball.remove()
    r.show()                                  # interactive window

## Layout

    core/include/pt/renderer.h   public C++ API (no CUDA/OptiX types). This is the renderer.
    core/src/                    host code (OptiX setup, BVHs, scene, lights, denoiser), CUDA kernels
    core/src/device/             OptiX device code: megakernel path tracer, BSDF, sampler
    viewer/                      optional GLFW viewer (libptviewer.so) + standalone C++ `ptview`
    python/src/bindings.cpp      thin nanobind module (_pathtracer)
    python/pathtracer/           Python package: Renderer/Object helpers, shapes, transforms, io, scenes
    examples/                    quickstart, cornell, materials, animation, interactive, OBJ loader, benchmark

`libptcore.so` has no Python dependency. A C++ program can link it directly; see `viewer/main.cpp`.

## Build

    ./build.sh                 # uses /usr/bin/python3 (has numpy, nanobind, Pillow)
    export PYTHONPATH=$PWD/python
    /usr/bin/python3 examples/01_quickstart.py

Requires CUDA ≥ 12, a driver with OptiX 9 (any R570+), CMake ≥ 3.24, Ninja, nanobind, numpy, and optionally GLFW for the viewer and Pillow for PNG/JPG I/O. The OptiX headers are the official MIT-licensed `NVIDIA/optix-dev` repo, which is cloned into `external/optix`. The OptiX runtime itself ships with the NVIDIA driver. To build for another GPU, pass `-DPT_CUDA_ARCH=86` (Ampere) or similar.

The extension is built for the interpreter you pass to `build.sh`. Your asdf default `python3` is a free-threaded 3.14t without numpy, so use `/usr/bin/python3`, or rebuild with another interpreter that has numpy and nanobind.

## Features

Rendering
- OptiX 9 hardware ray tracing. Two-level BVH: one compacted GAS per mesh/sphere set, plus an IAS rebuilt only when instances change. Any-hit is disabled everywhere.
- Megakernel path tracer in raygen using `optixTraverse` + Shader Execution Reordering (`optixReorder` with material-class hints). SER adds +22–45% on a 4070.
- Owen-scrambled, shuffled Sobol sampler (Burley 2020) for low-discrepancy convergence.
- Next-event estimation with MIS (power heuristic) for all light types. Russian roulette, optional firefly clamp.
- Lights:
  - emissive triangles and spheres, picked by power with an alias table; sphere lights use solid-angle cone sampling
  - HDR environment maps with 2D importance sampling and rotation
  - constant sky
  - sun with angular diameter (soft shadows), or a delta sun when the diameter is 0
- Thin-lens depth of field and progressive accumulation. Launches are auto-batched to about 25 ms each, which keeps GPU throughput high without tripping the display watchdog.
- OptiX AI denoiser (AOV model, albedo + normal guides) and AOV outputs.
- Tone mapping: AgX (default), ACES fitted, Reinhard, clamp. Also exposure and sRGB. Changing these never resets accumulation.

Materials (principled-style, `pt.Material`)
- base_color, metallic, roughness (GGX, VNDF sampling with spherical caps), ior, specular, clearcoat + clearcoat_roughness
- Multiple-scattering energy compensation for rough specular (Turquin 2019, with a precomputed albedo LUT). A white furnace test returns 1.000 for rough metals.
- transmission: smooth or rough dielectric (Walter 2007), Beer-Lambert absorption (attenuation_color/distance), thin_walled
- emission color × strength, one- or two-sided
- textures: base color, metallic-roughness (glTF packing), tangent-space normal map, emission. 8-bit (sRGB-aware) or float.

Scene API
- `add_mesh` (positions/indices, optional normals/uvs/per-triangle materials). It returns a geometry id that can be instanced any number of times.
- `add_spheres` builds many analytic spheres with optional per-sphere materials as a single geometry. A 20k-sphere scene runs at 420 Mpaths/s.
- `add_object`, `add_sphere`, `load_obj` return an `Object` handle with `.transform`, `.material`, `.visible` and `.remove()`.
- Low-level calls are also exposed: `add_instance`, `set_instance_transform`/`_material`/`_visible`, `remove_instance`, `remove_geometry`, `clear_scene`, `add_texture`, `set_material`, `get_material`.
- `r.camera`, `r.settings`, `r.environment` and `r.sun` are live views of the C++ structs. Edit them in place. `r.configure(**kw)` and `r.look_at(...)` are shortcuts.
- Output:
  - `r.ldr()` (uint8 RGBA), `r.color()` (float32 linear HDR), `r.albedo()`, `r.normal()`
  - `r.save()` writes .png/.jpg, .hdr (RGBE), .pfm or .npy
- Loaders: OBJ/MTL (fast C++ parser, Phong→principled conversion, textures), Radiance .hdr and .pfm, and anything Pillow reads.
- Viewer: `r.show(callback=fn)`, or drive `pt.Viewer(r)` yourself with `while v.frame(): ...`.
  - Mouse: LMB orbit, RMB pan, wheel zoom.
  - Keys: WASD/QE fly, N denoiser, P screenshot, Esc quit.
  - The image is displayed with CUDA-GL interop (no host copy).

## Performance (RTX 4070, 1920×1080, max_depth 8, `examples/benchmark.py`)

    scene        SER+auto batch   no SER
    cornell          552            453     Mpaths/s
    showcase         592            407
    spheres20k       421            305
    heavy_mesh       483            336     (2.1M instanced triangles, mixed glass/metal/plastic)

A "path" here means a full camera path with NEE at every bounce, so it's roughly 2 rays per bounce. Tuning notes:
- `settings.ser` should stay on (Ada has SER hardware).
- `samples_per_launch=0` (auto) is best for offline renders. The viewer always renders 1 spp per frame.
- OptiX's default register heuristic beat 48–128 caps in testing. You can override it with the env var `PT_MAX_REGS`.

## Validation

Tests that were run, all passing:
- White furnace (uniform env = 1, results within ±0.1%):
  - Lambert 1.000, plastic 1.000
  - metal at roughness 0/0.5/1: 1.000 / 1.0005 / 1.000
  - smooth glass 1.000 (both sphere and mesh)
  - thin glass 1.000, clearcoat 1.000
- Env-map importance sampling vs analytic irradiance: within 0.2%, with and without rotation.
- Sphere lights, scaled sphere lights and polygon lights vs closed-form irradiance: within 0.04%.

## Limitations / not implemented

- No alpha-cutout (any-hit) textures, motion blur, subsurface scattering or heterogeneous volumes. Interior media support only homogeneous absorption, with no nesting.
- Rough-dielectric energy loss is not compensated. Single-scatter Walter microfacets darken at roughness > 0.5.
- Emissive spheres with non-uniform instance scale (ellipsoids) render correctly but are light-sampled as spheres, which slightly biases their lighting.
- No glTF loader yet (OBJ only), and EXR read/write needs `imageio`.
