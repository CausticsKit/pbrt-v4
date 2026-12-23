# pbrt-v4 on CausticsKit

This is a fork of [pbrt-v4](https://github.com/mmp/pbrt-v4) that renders caustics with
[CausticsKit](https://github.com/CausticsKit/causticskit), a library that adds photon
mapping to a renderer you already have. pbrt was not written for the library, so the fork
shows what an integration looks like in a real renderer.

- **SPPM on the CPU.** `Integrator "sppm"` can find its photons with the library, in
  either of the two SPPM styles. pbrt's hash grid stays unchanged as the baseline, `grid`.
- **SPPM on the GPU.** With `--gpu`, pbrt's wavefront integrator renders `Integrator
  "sppm"` with the library's GPU lookups.
- **A caustics solver.** With `--gpu`, `Integrator "volpath"` can add caustic photons to
  its path tracing, after Conty Estevez and Kulla 2020.

All three also render participating media with photons. The branch `master` is upstream
pbrt-v4, so `git diff origin/master origin/causticskit` shows every change.

## Building

The fork needs CausticsKit 0.7. Install the library, whose [Installing][install] page
lists what it needs, then give pbrt the install folder.

```sh
git clone --branch v0.7.0 https://github.com/CausticsKit/causticskit.git
cmake -S causticskit -B causticskit/build -DCMAKE_BUILD_TYPE=Release
cmake --build causticskit/build --parallel
cmake --install causticskit/build --prefix <prefix>

git clone --recursive https://github.com/CausticsKit/pbrt-v4.git
cmake -S pbrt-v4 -B pbrt-v4/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<prefix>
cmake --build pbrt-v4/build --parallel --target pbrt_exe imgtool
```

**GPU.** As in upstream, `-DPBRT_OPTIX_PATH=<OptiX SDK>` turns on pbrt's GPU build. That
build needs the library's GPU runtime, so configure the library with
`-DCAUSTICSKIT_ENABLE_GPU=ON -DCAUSTICSKIT_OPTIX_INCLUDE=<OptiX SDK>/include`, and build
both with the same CUDA toolkit.

**Windows.** With the Visual Studio generator, leave out `-DCMAKE_BUILD_TYPE` and pass
`--config Release` to every `--build` and `--install`. A static library leaves oneTBB and
Embree for pbrt to link, so give pbrt's configure the library's `-DTBB_DIR` and
`-Dembree_DIR` too. Put the DLL folders of oneTBB and Embree on `PATH` before you run
`pbrt`.

## Rendering

The scenes in `csk/c4/scenes/` render as they are. Each writes an EXR file into the
current folder.

```sh
pbrt-v4/build/pbrt pbrt-v4/csk/c4/scenes/caustic-glass.pbrt          # pbrt's grid
pbrt-v4/build/pbrt --gpu pbrt-v4/csk/c4/scenes/caustic-glass.pbrt    # the library
```

On the CPU these scenes use pbrt's grid. Add `"string lookup" "photons"` to a scene's
`Integrator` line to render it with the library.

### `Integrator "sppm"`

pbrt's own parameters (`maxdepth`, `radius`, `photonsperiteration`, `seed`) work as
before, on the CPU and with `--gpu`. The fork adds three.

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `string lookup` | `grid`, `visiblepoints`, `photons` | `grid` on the CPU, `photons` with `--gpu` | What finds the photons near each visible point: pbrt's hash grid, or the library in one of [the two styles](#the-two-sppm-styles) |
| `float volumeradius` | above 0 | the value of `radius` | The first radius of a visible point inside a medium ([Participating media](#participating-media-and-the-hybrid)) |
| `bool rtcores` | `true`, `false` | `false` | Search the map on the GPU's ray tracing cores instead of with the library's tree walk. Needs `--gpu`: without it pbrt stops at the unused parameter |

```
Integrator "sppm" "float radius" 0.05 "string lookup" "photons"
```

- `grid` exists on the CPU only. With `--gpu` it renders as `visiblepoints` and warns.
- With `grid`, SPPM ignores a scene's media, as in upstream, and pbrt warns.
- With `--gpu`, SPPM refuses subsurface scattering, `regularize` and `--interactive`.

### `Integrator "volpath"` with `--gpu`

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `bool caustics_solver` | `true`, `false` | `false` | Add caustic photons to the path tracer ([the hybrid](#participating-media-and-the-hybrid)). The parameters below apply only with it |
| `integer photonsperiteration` | above 0 | the number of pixels | Photons traced before each pixel sample |
| `integer seed` | any | the value of `--seed` | Seed of the photons' random numbers |
| `string guide` | `off`, `learn` | `off` | `off` chooses each light in proportion to its power. `learn` also learns which part of each light's emission reaches the image |
| `integer guideres` | 0 or more | 16 | With `learn`: the largest side of a light's grid of cells. 0 removes the limit |
| `string guidecredit` | `picked`, `seen` | `picked` | With `learn`: a lookup credits the photon it picks, or every photon whose radius reaches it, as in Conty Estevez and Kulla 2020, §6.1 |
| `string media` | `points`, `beams` | `points` | In a medium: volume photons or photon beams |
| `bool rtcores` | `true`, `false` | `false` | As for `sppm`. Photon beams use OptiX either way |

```
Integrator "volpath" "bool caustics_solver" true "string guide" "learn"
```

The hybrid refuses `Integrator "sppm"`, a render without `--gpu`, `regularize`, subsurface
scattering, `mix` materials, media other than `homogeneous`, and `--interactive`.

## The two SPPM styles

Each iteration must find every pair of a visible point and a photon that lie within the
pixel's radius of each other. Either side can go into the map, and the library's
[SPPM guide][sppm] explains both styles.

| | Visible points (`visiblepoints`) | Photon storing (`photons`) |
|---|---|---|
| The map holds | The visible points, each with its pixel's radius | The photons |
| The map is queried by | Each photon, at every vertex of its path after the first | Each visible point, after the photons are traced |
| Photons no pixel can receive | Cost a lookup that finds nothing | Are culled before they are stored (Kern et al. 2023) |

In both styles `csk::radius::sppm_update` replaces pbrt's radius update. With `--gpu` the
two styles share one path ([GPU rendering][gpu]): each pass stores its side, the library
lists the pairs, and one pbrt kernel credits them.

## Where the integration code is

The fork marks what it adds to pbrt's files with `CausticsKit` comments. pbrt's other
wavefront files call the ones below through short hooks.

| File | What to read |
|---|---|
| `CMakeLists.txt` | `find_package(CausticsKit ...)` and the link lines for `CausticsKit::runtime` and `CausticsKit::gpu` |
| `src/pbrt/cpu/integrators.cpp` | `SPPMIntegrator::Render`: the three lookups side by side |
| `src/pbrt/wavefront/causticskit.h` | The library's device on pbrt's CUDA device and OptiX context, and the loop over a list of pairs |
| `src/pbrt/wavefront/photons.h`, `photons.cpp` | Photon tracing on pbrt's wavefront queues, shared by SPPM and the hybrid |
| `src/pbrt/wavefront/sppm.h`, `sppm.cpp` | SPPM with `--gpu`: the pixel records, the passes and the credit of the pairs |
| `src/pbrt/wavefront/hybrid.h`, `hybrid.cpp` | The hybrid: its photons, picks, MIS weights, guide and media |

## Participating media and the hybrid

**Media in SPPM.** `visiblepoints` and `photons` trace a scene's media, on the CPU and
with `--gpu`. A camera path's first real scatter in a medium is its visible point, which
gathers the medium's photons in a ball, the volume radiance estimate of Jensen and
Christensen 1998. All pixels share the ball's radius, which starts at `volumeradius` and
shrinks every iteration (Knaus and Zwicker 2011) with α = 4/7, their 2/3 carried over to
three dimensions. Photon weights use hero wavelength spectral MIS (Wilkie et al. 2014), as
`volpath` does for camera paths. Declare a bounded medium, such as `uniformgrid`, after
`WorldBegin`. pbrt does not place a medium that is declared earlier in world space.

**The hybrid.** `caustics_solver` renders the hybrid of Conty Estevez and Kulla 2020
(CK20): `volpath` with caustics from photons. A photon passes *casters*, which are
surfaces without a diffuse lobe, and ends on the first *receiver*, a surface with a
diffuse lobe, where it is stored if it passed a caster. At each receiver a camera path
picks one photon near it, and CK20's approximate MIS weighs it against the path tracer, so
a caustic that both can render is counted once ([Glossy caustics with MIS][mis]).
`"string guide" "learn"` turns on the library's [guided emission][guiding] (CK20 §4-5).
Use it for scenes in which few photons reach what the camera sees.

In a `homogeneous` medium the hybrid also renders volume caustics. With `"string media"
"points"`, each camera ray gathers the photons along it with the beam radiance estimate
(Jarosz et al. 2008). With `"beams"`, a photon stores its segments through the medium as
photon beams (CK20 §6.2, Jarosz, Nowrouzezahrai, Sadeghi and Jensen 2011). The library's
[Volumes][volumes] guide compares the two.

## Differences from upstream pbrt

In CPU-only builds, `grid` at one thread renders the fork's scenes as upstream pbrt-v4
does, bit for bit. The library lookups differ from the grid in two ways. pbrt's grid can
hold a visible point twice in a bucket and then credits a photon to it twice, while the
library credits each pair once. pbrt's SPPM also credits photons on `interface` surfaces,
which the library lookups skip, as pbrt's path integrators do.

The fork also fixes a few upstream bugs. `git diff origin/master origin/causticskit` shows
them.

## Checking and measuring

The scripts in `csk/` compare the fork with upstream pbrt-v4, and each script's docstring
gives its usage. They need Python 3 with NumPy, and `timing.py` and `prof/run.py` run only
on Linux. `c4/c4.py` checks that the library lookups render what pbrt's grid renders,
`timing.py` times the three lookups against upstream, `lines.py` counts the lines of code
that each style adds to pbrt and replaces, and `prof/run.py` runs the profiling build. Two
CMake options, both off by default, make the builds they need. `PBRT_CSK_PROFILE` adds
phase timers to SPPM and the hybrid. `PBRT_CSK_ORACLE_DUPS` makes the library lookups
repeat the grid's duplicate credits, so that `c4.py` can compare images pixel by pixel.

## Results

**Correctness.** Apart from `interface` surfaces, the library lookups find the pairs that
pbrt's grid finds, each pair once. With the duplicate credits added back, their images
match upstream's to float rounding, which `c4.py` takes as a relative difference of 1e-5
in a pixel. The two library lookups match each other as closely, and `photons` renders the
same bits at any thread count. On the fork's scenes, the duplicates are under 0.1% of the
grid's credits.

**Speed.** The library's [Performance][performance] page times its SPPM lookups and builds
against pbrt-v4's grid, and `csk/timing.py` measures whole renders on your own machine.

## Tested platforms and licence

The fork has been built and run on Linux (GCC 16, CUDA 13, OptiX 9.1) and on Windows (MSVC
19.42, CUDA 12.8, OptiX 9.1). macOS has not been tested. pbrt-v4 is licensed under
Apache-2.0 ([LICENSE.txt](LICENSE.txt)), and each pbrt source file that the fork changes
says so in its header. The library's [References][references] page lists the works cited
here, except Jensen and Christensen 1998, *Efficient Simulation of Light Transport in
Scenes with Participating Media Using Photon Maps* (SIGGRAPH 1998).

[install]: https://github.com/CausticsKit/causticskit/blob/main/docs/getting-started/install.md
[sppm]: https://github.com/CausticsKit/causticskit/blob/main/docs/guides/sppm.md
[gpu]: https://github.com/CausticsKit/causticskit/blob/main/docs/guides/gpu.md
[mis]: https://github.com/CausticsKit/causticskit/blob/main/docs/guides/mis.md
[guiding]: https://github.com/CausticsKit/causticskit/blob/main/docs/guides/guiding.md
[volumes]: https://github.com/CausticsKit/causticskit/blob/main/docs/guides/volumes.md
[performance]: https://github.com/CausticsKit/causticskit/blob/main/docs/performance.md
[references]: https://github.com/CausticsKit/causticskit/blob/main/docs/reference/references.md
