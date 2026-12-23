#!/usr/bin/env python3
r"""pbrt-v4's SPPM on CausticsKit must match pbrt-v4's own SPPMIntegrator (spectral,
passLambda) within the replica confidence interval, for each of the fork's library
lookups (`Integrator "sppm" "string lookup"`): visiblepoints, the visible-points style,
and photons, the photon-storing style. grid is pbrt's own code.

The oracle is pbrt built from unmodified master, which rejects the unused "lookup", so it
renders each scene as it is; the fork renders a sibling copy, <scene>.csk-<lookup>-<pid>.pbrt,
with the lookup inserted after its one `Integrator "sppm"` (deleted afterwards; pbrt
resolves includes from the scene's directory). `--seed s` drives both the camera sampler
and the photons' permutations, so seeds give independent replicas. Oracle images are
cached by (oracle sha256, scene sha256, seed, threads) in --cache, shared by the gates and
both lookups. numpy only.

Gates (--gate):
- c4, per scene, for --lookup:
  1. Primary, deterministic and paired (needs --dups DIR), on the first --dups-seeds
     seeds: the dups build (below), which runs the lookup but credits each
     (visible point, photon) pair as often as the oracle's grid lists the visible point
     (SPPM_DUPS=1), after the oracle's tests (in its grid bounds, d2 <= r^2), matches the
     oracle to ROUNDING per pixel; and crediting each pair those tests take once
     (SPPM_DUPS=once), it matches the lookup: bitwise for photons, within ROUNDING for
     visiblepoints and bitwise at --nthreads 1 (seed first-seed), outside the pixels of
     boundary pairs, where the oracle's tests and the lookup's d2 < r^2 in float disagree
     (counted and reported). So dups(k) matches the oracle and dups(1) the lookup: the
     lookup differs from the oracle by the duplicates only. A lookup that credits a pair
     twice, or with the wrong radius, fails the second half.
  2. Threads: the lookup at --nthreads 1 against its default image: bitwise for photons
     (block keys are photon indices, the cull is order-free), ROUNDING for visiblepoints
     (pbrt's float atomics, as upstream).
  3. Secondary, reported: R oracle replicas (seeds 0..R-1, offset by --first-seed) against
     R lookup replicas (seeds R..2R-1). Per RGB channel, Welch's t on the replicas' image
     means and on their 8x8 tile means, and Holm's procedure at family-wise alpha over the
     3 image means and, separately, over all tiles and channels (Holm rejects something
     iff the smallest p < alpha / tests). Always beside the null control: the oracle on
     seeds R..2R-1 against the same oracle seeds 0..R-1, the same split without the
     library. caustic-prism's split fails it, and Welch's t is liberal on its skewed
     replicas. R = 64: a tile biased by about one replica standard deviation of its
     mean is found with power 0.8 (z = 4.6 for 768 tests at alpha 0.01, plus 0.84, times
     sqrt(2 / 64)). Per-pixel p-values and the paired same-seed differences are reported.
  A scene passes if 1 and 2 hold.
- dups: the emulation alone, for --lookup. The dups build at --nthreads 1 against the
  oracle at --nthreads 1, and at default threads, within ROUNDING per pixel on --seeds
  seeds; for visiblepoints within TIGHT at one thread (each pixel's credits arrive in
  photon order, as in the oracle, so bitwise is expected; photons sums in map order).
- cross: visiblepoints against photons at default threads within ROUNDING per pixel on
  --seeds seeds: both find exactly the pairs with d2 < r^2, so only the summation
  order of Phi differs.
- native: grid at --nthreads 1 bitwise equal to the oracle at --nthreads 1 on --seeds
  seeds, with equal --stats lines for visible points checked, grid cells per visible point
  and photon paths; at default threads, seed 0, within ROUNDING, beside the oracle
  against itself.

Every fork binary is checked before use: if its directory holds build.ninja, ninja must
have nothing to do; it must be built like the binaries it is compared with bitwise, with
pbrt's GPU renderer or without (check_alike); it must not be a measurement build (the dups
build prints markers under SPPM_DUPS=1, the profiling build always); and its --stats must
show the intended lookup ran: grid checks visible points, visiblepoints indexes them,
photons stores photons, and no other lookup's counter moves. Each dups render is checked
alike, but must print its lookup's own marker (dups-vp or dups-ph; grid prints none) with
credits summed over its iterations above 0, so the lookup's emulation ran.

--dups DIR (and --gate dups) makes the dups build in DIR: this repository's pbrt with the
CMake option PBRT_CSK_ORACLE_DUPS (src/pbrt/cpu/oracledups.h), CPU only, its other settings
--library's (build_variant). The emulation is evidence, not a fix, and supports scenes
without media, as upstream's grid does.

Scenes: scenes/*.pbrt, and killeroo-gold-sppm.pbrt from pbrt-v4-scenes, which is not
committed because the killeroo states no licence. Make it with
  git clone --filter=blob:none --sparse https://github.com/mmp/pbrt-v4-scenes \
      pbrt-v4-scenes && cd pbrt-v4-scenes &&
  git checkout 30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572 &&
  git sparse-checkout set killeroos && cd killeroos &&
  sed -e 's/killeroo-gold\.exr/killeroo-gold-sppm.exr/' -e 's/\[ 1026 \]/[ 192 ]/' \
      -e 's/\[ 1368 \]/[ 256 ]/' -e 's/pixelsamples" \[ 512 \]/pixelsamples" [ 16 ]/' \
      -e '/^WorldBegin/i Integrator "sppm" "integer maxdepth" [ 6 ] "float radius" [ 3 ]' \
      killeroo-gold.pbrt > killeroo-gold-sppm.pbrt

Usage: c4.py --oracle build-master/pbrt --library build/pbrt
             [--gate c4|dups|cross|native] [--lookup visiblepoints|photons]
             [--dups out/dups] [--replicas 64]
             [--first-seed 0] [--seeds 2]
             [--out DIR] [scene.pbrt ...]   (default: scenes/*.pbrt)
"""

import argparse
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

ROUNDING = 1e-5  # relative difference above float summation-order noise
TIGHT = 1e-6  # the visible-points emulation at one thread, where bitwise is expected
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
LOOKUPS = ("grid", "visiblepoints", "photons")
# --stats counters: what each lookup moves, and the native gate's lines
COUNTERS = {"grid": "Visible points checked per photon intersection",
            "visiblepoints": "Visible points indexed", "photons": "Photons stored"}
NATIVE_STATS = (COUNTERS["grid"], "Grid cells per visible point", "Photon paths followed")
MARKERS = ("dups-vp iter", "dups-ph iter", "sppm-prof")  # measurement builds, under MARK_ENV
DUPS_MARKER = {"visiblepoints": "dups-vp iter", "photons": "dups-ph iter"}
MARK_ENV = dict(os.environ, SPPM_DUPS="1")


def build_variant(option, out, like, gpu=False, defs=(), build_it=True):
    """This repository's pbrt with the CMake option `option` on (a measurement build),
    built in out and returned. It takes its build type, CausticsKit_DIR and
    PBRT_FLOAT_AS_DOUBLE from `like`'s build directory, and with gpu its PBRT_OPTIX_PATH
    (else it is CPU only), plus defs. Without build_it it only names the binary, and
    check_fresh tells whether it is up to date."""
    out = os.path.abspath(out)
    if not build_it:
        return os.path.join(out, "pbrt")
    if not os.path.isfile(os.path.join(out, "build.ninja")):
        cache = dict(line.strip().split("=", 1) for line in
                     open(os.path.join(os.path.dirname(like), "CMakeCache.txt"))
                     if "=" in line and not line.startswith(("#", "//")))
        keep = ("CMAKE_BUILD_TYPE", "CausticsKit_DIR", "PBRT_FLOAT_AS_DOUBLE") + \
            (("PBRT_OPTIX_PATH",) if gpu else ())
        subprocess.run(["cmake", "-S", REPO, "-B", out, "-G", "Ninja", f"-D{option}=ON",
                        *[f"-D{k}={v}" for k, v in cache.items() if k.split(":")[0] in keep],
                        *(() if gpu else ("-DPBRT_OPTIX_PATH=",)), *defs], check=True,
                       stdout=subprocess.DEVNULL)
    subprocess.run(["ninja", "-C", out, "pbrt"], check=True, stdout=subprocess.DEVNULL)
    return os.path.join(out, "pbrt")


def gpu_build(pbrt):
    """Whether pbrt's Ninja build compiles the GPU renderer; None without a build.ninja."""
    ninja = os.path.join(os.path.dirname(os.path.realpath(pbrt)), "build.ninja")
    if not os.path.isfile(ninja):
        return None
    return "PBRT_BUILD_GPU_RENDERER" in open(ninja).read()


def check_alike(args):
    """The gates' bitwise checks compare CPU renders of like builds: a GPU build compiles
    pbrt's core sources with nvcc, which can round them differently. native compares the
    oracle and --library; c4 the dups build, which is CPU only, and --library; dups the
    dups build and the oracle."""
    pairs = {"native": (args.oracle, args.library), "c4": (args.library,),
             "dups": (args.oracle,), "cross": ()}[args.gate]
    gpu = {gpu_build(b) for b in pairs} | ({False} if args.gate in ("c4", "dups") else set())
    if {True, False} <= gpu:
        sys.exit(f"--gate {args.gate} compares {' and '.join(pairs)}"
                 f"{' with the CPU-only dups build' if args.gate != 'native' else ''}: build "
                 "them alike, with the GPU renderer or without")


def check_fresh(pbrt):
    """A fork binary must be its working tree's build."""
    build = os.path.dirname(os.path.abspath(pbrt))
    if os.path.isfile(os.path.join(build, "build.ninja")):
        r = subprocess.run(["ninja", "-C", build, "-n", "pbrt"], capture_output=True, text=True)
        if "no work to do" not in r.stdout:
            sys.exit(f"{pbrt} is out of date with its sources: run ninja -C {build}")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_pfm(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF", path
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        img = np.fromfile(f, dtype="<f4" if scale < 0 else ">f4").reshape(h, w, 3)
    return img[::-1].astype(np.float64)  # PFM rows run bottom to top


def write_pfm(path, img):
    with open(path, "wb") as f:
        f.write(b"PF\n%d %d\n-1\n" % (img.shape[1], img.shape[0]))
        f.write(img[::-1].astype("<f4").tobytes())


def with_lookup(scene, lookup):
    """The sibling scene that selects `lookup`; the caller deletes it."""
    text = open(scene).read()
    if text.count('Integrator "sppm"') != 1:
        sys.exit(f'{scene}: needs exactly one Integrator "sppm"')
    path = f"{os.path.splitext(scene)[0]}.csk-{lookup}-{os.getpid()}.pbrt"
    with open(path, "x") as f:
        f.write(text.replace('Integrator "sppm"',
                             f'Integrator "sppm" "string lookup" [ "{lookup}" ]'))
    return path


def render(pbrt, scene, seed, out, threads=None, env=None, lookup=None, stats=False):
    """The image, the seconds, and pbrt's output; lookup None renders the scene as it is."""
    path = with_lookup(scene, lookup) if lookup else scene
    cmd = [pbrt, "--quiet", "--seed", str(seed), "--outfile", out, path]
    if threads:
        cmd[1:1] = ["--nthreads", str(threads)]
    if stats:
        cmd.insert(1, "--stats")
    try:
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        dt = time.perf_counter() - t0
    finally:
        if lookup:
            os.remove(path)
    if r.returncode:
        sys.exit(f"{' '.join(cmd)} failed:\n{r.stdout}{r.stderr}")
    img = read_pfm(out)
    os.remove(out)
    return img, dt, r.stdout + r.stderr


def stat(output, name):
    """A --stats line's first number; 0 when pbrt leaves the counter out."""
    m = re.search(re.escape(name) + r"\s+([\d.]+)", output)
    return float(m.group(1)) if m else 0.0


def check_signature(pbrt, output, lookup, markers=MARKERS):
    """The output of a --stats render under MARK_ENV must come from a build that prints
    none of `markers` and ran `lookup`."""
    for m in markers:
        if m in output:
            sys.exit(f"{pbrt} is a measurement build ('{m}')")
    moved = {k for k, name in COUNTERS.items() if stat(output, name) > 0}
    if moved != {lookup}:
        sys.exit(f"{pbrt}: lookup {lookup} moved the counters of {sorted(moved) or 'none'}")


class Oracle:
    """The oracle's images, cached by (binary, scene, seed, threads)."""

    def __init__(self, pbrt, cache):
        self.pbrt, sha = pbrt, sha256(pbrt)
        ref = os.path.join(os.path.dirname(os.path.abspath(pbrt)), "pbrt.sha256")
        if os.path.isfile(ref) and open(ref).read().split()[0] != sha:
            sys.exit(f"{pbrt} does not match {ref}")
        self.dir = os.path.join(cache, sha[:16])
        os.makedirs(self.dir, exist_ok=True)

    def __call__(self, scene, seed, tmp, threads=None):
        key = f"{os.path.splitext(os.path.basename(scene))[0]}-{sha256(scene)[:12]}"
        path = os.path.join(self.dir, f"{key}-s{seed}-t{threads or 'all'}.pfm")
        if not os.path.isfile(path):
            img, _, _ = render(self.pbrt, scene, seed, tmp, threads)
            write_pfm(path + ".new", img)
            os.replace(path + ".new", path)
        return read_pfm(path)


# Student's t through the regularized incomplete beta function, by Lentz's continued
# fraction (Numerical Recipes, 3rd ed., 6.4).
def _betacf(a, b, x, eps=1e-15, tiny=1e-300):
    qab, qap, qam = a + b, a + 1, a - 1
    c = np.ones_like(x)
    d = 1 - qab * x / qap
    d = 1 / np.where(np.abs(d) < tiny, tiny, d)
    h = d.copy()
    for m in range(1, 10000):
        for aa in (m * (b - m) * x / ((qam + 2 * m) * (a + 2 * m)),
                   -(a + m) * (qab + m) * x / ((a + 2 * m) * (qap + 2 * m))):
            d = 1 + aa * d
            d = 1 / np.where(np.abs(d) < tiny, tiny, d)
            c = 1 + aa / c
            c = np.where(np.abs(c) < tiny, tiny, c)
            h = h * d * c
        if np.all(np.abs(d * c - 1) < eps):
            return h
    raise RuntimeError("betacf did not converge")


def betainc(a, b, x):
    a, b, x = np.broadcast_arrays(*(np.asarray(v, np.float64) for v in (a, b, x)))
    lgamma = np.vectorize(math.lgamma)
    xc = np.clip(x, 1e-300, 1 - 1e-16)
    front = np.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * np.log(xc) + b * np.log1p(-xc))
    swap = x >= (a + 1) / (a + b + 2)
    cf = _betacf(np.where(swap, b, a), np.where(swap, a, b), np.where(swap, 1 - xc, xc))
    r = np.where(swap, 1 - front * cf / b, front * cf / a)
    return np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, r))


def t_pvalue(t, df):  # two-sided
    t, df = np.broadcast_arrays(np.asarray(t, np.float64), np.asarray(df, np.float64))
    with np.errstate(over="ignore", invalid="ignore"):
        x = np.where(np.isinf(t), 0.0, df / (df + t * t))
    return betainc(df / 2, 0.5, x)


def t_quantile(p_two_sided, df):  # |t| with two-sided p, by bisection
    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if t_pvalue(mid, df) > p_two_sided else (lo, mid)
    return 0.5 * (lo + hi)


def welch(a, b):
    """Welch's t for mean(b) - mean(a) over axis 0: t, df, difference, standard error."""
    na, nb = len(a), len(b)
    va, vb = a.var(0, ddof=1) / na, b.var(0, ddof=1) / nb
    diff, se2 = b.mean(0) - a.mean(0), va + vb
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se2 > 0, diff / np.sqrt(se2), np.where(diff == 0, 0.0, np.inf))
        df = np.where(se2 > 0, se2**2 / (va**2 / (na - 1) + vb**2 / (nb - 1)), na + nb - 2)
    return t, df, diff, np.sqrt(se2)


def holm_min(p):
    """Holm's smallest adjusted p: it rejects something at alpha iff this is < alpha."""
    p = np.ravel(p)
    return float(min(1.0, p.min() * p.size))


def bh_discoveries(p, q):
    p = np.sort(np.ravel(p))
    below = np.nonzero(p <= q * np.arange(1, p.size + 1) / p.size)[0]
    return int(below[-1] + 1) if below.size else 0


def tiles(imgs, n):
    r, h, w, c = imgs.shape
    h, w = h // n * n, w // n * n
    return imgs[:, :h, :w].reshape(r, h // n, n, w // n, n, c).mean(axis=(2, 4))


def rel_diff(a, b):
    """Per pixel, the largest channel difference over the largest channel magnitude: a
    channel that nearly cancels (dispersion gives negative sRGB) is not a large error."""
    m = np.maximum(np.abs(a), np.abs(b)).max(axis=-1)
    d = np.abs(a - b).max(axis=-1)
    return np.where(m > 0, d / np.where(m > 0, m, 1), 0.0)


def unpaired(a, b, alpha, tile):
    """Welch's t and Holm on image means and tile means, for b against a."""
    t, df, diff, se = welch(a.mean(axis=(1, 2)), b.mean(axis=(1, 2)))
    p = t_pvalue(t, df)
    ref = a.mean(axis=(0, 1, 2))
    half = np.array([t_quantile(0.01, d) for d in df]) * se
    res = {"image_mean": {"rel_diff": (diff / ref).tolist(),
                          "rel_ci99": [((diff - half) / ref).tolist(),
                                       ((diff + half) / ref).tolist()],
                          "p": p.tolist(), "holm_min_p": holm_min(p)}}
    t, df, _, _ = welch(tiles(a, tile), tiles(b, tile))
    p = t_pvalue(t, df)
    res["tiles"] = {"tests": int(p.size), "holm_min_p": holm_min(p),
                    "frac_p_below_alpha": float((p < alpha).mean()),
                    "bh_discoveries": bh_discoveries(p, alpha)}
    res["pass"] = bool(res["image_mean"]["holm_min_p"] >= alpha and
                       res["tiles"]["holm_min_p"] >= alpha)
    return res


def dups_render(args, scene, seed, tmp, threads=None, mode="1"):
    """The dups build's image for args.lookup under SPPM_DUPS=mode ("1": upstream's
    credits; "once": its tests' pairs once), its credits summed over the iterations (once:
    the pairs upstream's tests take; upstream: as often as its grid lists them; boundary:
    the pairs where those tests and the lookup's disagree), and the boundary pairs' pixels.
    The build must be the dups build, not the profiling one, have run args.lookup, and
    have credited something, so the emulation ran."""
    img, _, out = render(args.dups, scene, seed, tmp, threads, dict(MARK_ENV, SPPM_DUPS=mode),
                         args.lookup, stats=True)
    check_signature(args.dups, out, args.lookup, ("sppm-prof",))
    marker = DUPS_MARKER[args.lookup]
    lines = [line.split() for line in out.splitlines() if line.startswith(marker)]
    credits = {k: sum(int(f[i]) for f in lines)
               for k, i in (("once", 5), ("upstream", 7), ("boundary", 9))}
    if not credits["once"]:
        sys.exit(f"{args.dups} credited nothing under '{marker}' for {args.lookup} (seed {seed})")
    mask = np.zeros(img.shape[:2], bool)
    for line in out.splitlines():
        if line.startswith("dups-boundary "):
            x, y = map(int, line.split()[1:3])
            mask[y, x] = True
    return img, credits, mask


def gate_c4(args, scene, tmp, log):
    R, alpha, b, L = args.replicas, args.alpha, args.first_seed, args.lookup
    one, _, output = render(args.library, scene, b, tmp, 1, MARK_ENV, L, stats=True)
    check_signature(args.library, output, L)

    def series(seeds, label):
        imgs, secs = [], []
        for s in seeds:
            img, dt, _ = render(args.library, scene, s, tmp, lookup=L)
            imgs.append(img)
            secs.append(dt)
        log(f"{label}: {len(seeds)} renders, {np.mean(secs):.2f} s each")
        return np.array(imgs)

    oracle = np.array([args.oracle(scene, s, tmp) for s in range(b, b + R)])
    null = np.array([args.oracle(scene, s, tmp) for s in range(b + R, b + 2 * R)])
    log(f"oracle: seeds {b}..{b + 2 * R - 1}")
    library = series(range(b + R, b + 2 * R), f"{L} seeds R..2R-1")
    paired = series(range(b, b + R), f"{L} seeds 0..R-1")
    res = {"scene": scene, "lookup": L, "replicas": R, "first_seed": b, "alpha": alpha,
           "shape": list(oracle.shape[1:])}

    # 1. Primary, paired: the duplicates emulated match the oracle, and the pairs credited
    # once match the lookup, outside boundary pixels.
    n = min(args.dups_seeds, R)
    rel = once_rel = 0.0
    credits = {"once": 0, "upstream": 0, "boundary": 0}
    boundary_pixels = 0
    once_bitwise = True
    for s in range(n):
        img, c, _ = dups_render(args, scene, b + s, tmp)
        rel = max(rel, float(rel_diff(oracle[s], img).max()))
        credits = {k: v + c[k] for k, v in credits.items()}
        img, _, mask = dups_render(args, scene, b + s, tmp, mode="once")
        boundary_pixels += int(mask.sum())
        once_rel = max(once_rel, float(rel_diff(img, paired[s])[~mask].max()))
        once_bitwise &= bool(np.array_equal(img[~mask], paired[s][~mask]))
    one_bitwise = True
    if L == "visiblepoints":  # one thread: each pixel's credits in photon order
        img, _, mask = dups_render(args, scene, b, tmp, 1, "once")
        boundary_pixels += int(mask.sum())
        one_bitwise = bool(np.array_equal(img[~mask], one[~mask]))
    res["dups"] = {"seeds": n, "max_rel_vs_oracle": rel, "matches": rel <= ROUNDING,
                   "excess_credits": (credits["upstream"] - credits["once"]) /
                   max(credits["once"], 1),
                   "boundary_pairs": credits["boundary"], "boundary_pixels": boundary_pixels,
                   "once_max_rel_vs_lookup": once_rel, "once_bitwise": once_bitwise,
                   "once_one_thread_bitwise": one_bitwise}
    once_ok = once_bitwise if L == "photons" else once_rel <= ROUNDING and one_bitwise

    # 2. Threads.
    if L == "photons":
        res["threads"] = {"bitwise": bool(np.array_equal(one, paired[0]))}
        res["threads"]["pass"] = res["threads"]["bitwise"]
    else:
        res["threads"] = {"max_rel": float(rel_diff(one, paired[0]).max())}
        res["threads"]["pass"] = res["threads"]["max_rel"] <= ROUNDING
    res["pass"] = bool(rel <= ROUNDING and once_ok and res["threads"]["pass"])

    # 3. Secondary: unpaired, beside the null control on the same split.
    res["unpaired"] = unpaired(oracle, library, alpha, args.tile)
    res["null_control"] = unpaired(oracle, null, alpha, args.tile)
    rel = rel_diff(oracle, paired)
    beyond = rel > ROUNDING
    d = (oracle.mean(axis=(1, 2, 3)) - paired.mean(axis=(1, 2, 3))) / oracle.mean()
    half = t_quantile(0.01, R - 1) * d.std(ddof=1) / math.sqrt(R)
    res["paired"] = {"max_rel": float(rel.max()),
                     "pixels_beyond_rounding_per_seed": float(beyond.sum(axis=(1, 2)).mean()),
                     "bitwise_identical_seeds": int(sum(np.array_equal(o, l)
                                                        for o, l in zip(oracle, paired))),
                     "oracle_minus_library_rel_mean": float(d.mean()),
                     "rel_ci99": [float(d.mean() - half), float(d.mean() + half)]}
    t, df, _, _ = welch(oracle, library)
    p = t_pvalue(t, df)
    res["pixels"] = {"tests": int(p.size), "frac_p_below_alpha": float((p < alpha).mean()),
                     "bh_discoveries": bh_discoveries(p, alpha)}
    name = os.path.splitext(os.path.basename(scene))[0]
    write_pfm(os.path.join(args.out, f"{name}-oracle-mean.pfm"), oracle.mean(0))
    write_pfm(os.path.join(args.out, f"{name}-{L}-mean.pfm"), library.mean(0))
    write_pfm(os.path.join(args.out, f"{name}-{L}-paired-diff.pfm"), (oracle - paired).mean(0))
    u, nc = res["unpaired"], res["null_control"]
    res["summary"] = (
        f"dups max rel {res['dups']['max_rel_vs_oracle']:.3g}, once vs lookup max rel "
        f"{once_rel:.3g} (bitwise {once_bitwise}, one thread {one_bitwise}; boundary pairs "
        f"{credits['boundary']}), excess credits {res['dups']['excess_credits'] * 100:.3f} % "
        f"| threads "
        f"{res['threads']} | unpaired: image Holm p {u['image_mean']['holm_min_p']:.3g}, tiles "
        f"{u['tiles']['holm_min_p']:.3g} (null control {nc['image_mean']['holm_min_p']:.3g}, "
        f"{nc['tiles']['holm_min_p']:.3g}) | paired: oracle-library "
        f"{res['paired']['oracle_minus_library_rel_mean'] * 100:.4f} %")
    return res


def gate_dups(args, scene, tmp, log):
    L = args.lookup
    res = {"scene": scene, "lookup": L, "seeds": args.seeds, "one_thread": [], "default": []}
    for s in range(args.first_seed, args.first_seed + args.seeds):
        for threads, key in ((1, "one_thread"), (None, "default")):
            img, _, _ = dups_render(args, scene, s, tmp, threads)
            o = args.oracle(scene, s, tmp, threads)
            res[key].append({"seed": s, "bitwise": bool(np.array_equal(o, img)),
                             "max_rel": float(rel_diff(o, img).max())})
    one = TIGHT if L == "visiblepoints" else ROUNDING
    res["pass"] = bool(all(r["max_rel"] <= one for r in res["one_thread"]) and
                       all(r["max_rel"] <= ROUNDING for r in res["default"]))
    res["summary"] = (f"one thread: max rel {max(r['max_rel'] for r in res['one_thread']):.3g}"
                      f", bitwise {sum(r['bitwise'] for r in res['one_thread'])}/{args.seeds}"
                      f" | default: max rel {max(r['max_rel'] for r in res['default']):.3g}")
    return res


def gate_cross(args, scene, tmp, log):
    res = {"scene": scene, "seeds": []}
    for s in range(args.first_seed, args.first_seed + args.seeds):
        imgs = {}
        for L in ("visiblepoints", "photons"):
            imgs[L], _, output = render(args.library, scene, s, tmp, env=MARK_ENV, lookup=L,
                                        stats=True)
            check_signature(args.library, output, L)
        res["seeds"].append({"seed": s, "max_rel": float(rel_diff(*imgs.values()).max())})
    worst = max(r["max_rel"] for r in res["seeds"])
    res["pass"] = worst <= ROUNDING
    res["summary"] = f"visiblepoints vs photons: max rel {worst:.3g}"
    return res


def gate_native(args, scene, tmp, log):
    res = {"scene": scene, "one_thread": []}
    for s in range(args.first_seed, args.first_seed + args.seeds):
        g, _, gout = render(args.library, scene, s, tmp, 1, MARK_ENV, "grid", stats=True)
        check_signature(args.library, gout, "grid")
        o, _, oout = render(args.oracle.pbrt, scene, s, tmp, 1, stats=True)
        stats = {k: [stat(gout, k), stat(oout, k)] for k in NATIVE_STATS}
        res["one_thread"].append({"seed": s, "bitwise": bool(np.array_equal(g, o)),
                                  "stats_equal": all(a == b for a, b in stats.values()),
                                  "stats": stats})
    s = args.first_seed
    g, _, _ = render(args.library, scene, s, tmp, lookup="grid")
    o, _, _ = render(args.oracle.pbrt, scene, s, tmp)
    o2 = args.oracle(scene, s, tmp)
    res["default"] = {"seed": s, "max_rel": float(rel_diff(g, o).max()),
                      "oracle_vs_oracle_max_rel": float(rel_diff(o2, o).max())}
    res["pass"] = bool(all(r["bitwise"] and r["stats_equal"] for r in res["one_thread"]) and
                       res["default"]["max_rel"] <= ROUNDING)
    res["summary"] = (f"one thread: bitwise {sum(r['bitwise'] for r in res['one_thread'])}/"
                      f"{len(res['one_thread'])}, stats equal "
                      f"{all(r['stats_equal'] for r in res['one_thread'])} | default: max rel "
                      f"{res['default']['max_rel']:.3g} (oracle vs oracle "
                      f"{res['default']['oracle_vs_oracle_max_rel']:.3g})")
    return res


GATES = {"c4": gate_c4, "dups": gate_dups, "cross": gate_cross, "native": gate_native}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenes", nargs="*",
                    default=sorted(glob.glob(os.path.join(HERE, "scenes", "*.pbrt"))))
    ap.add_argument("--oracle", required=True, help="pbrt from unmodified master")
    ap.add_argument("--library", required=True, help="pbrt from this fork")
    ap.add_argument("--gate", choices=GATES, default="c4")
    ap.add_argument("--lookup", choices=LOOKUPS[1:], default="photons")
    ap.add_argument("--dups", metavar="DIR", help="make the dups build here")
    ap.add_argument("--dups-seeds", type=int, default=8)
    ap.add_argument("--replicas", type=int, default=64)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=2, help="for the dups, cross and native gates")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--tile", type=int, default=8)
    ap.add_argument("--cache", default=os.path.join(REPO, "out", "oracle-cache"))
    ap.add_argument("--out", default=os.path.join(REPO, "out", "c4"))
    args = ap.parse_args()
    if args.gate in ("c4", "dups") and not args.dups:
        ap.error(f"--gate {args.gate} needs --dups DIR")
    os.makedirs(args.out, exist_ok=True)
    check_fresh(args.library)
    check_alike(args)
    args.oracle = Oracle(args.oracle, args.cache)
    if args.dups:
        args.dups = build_variant("PBRT_CSK_ORACLE_DUPS", args.dups, args.library)
    t0 = time.perf_counter()
    results = []
    for scene in args.scenes:
        name = os.path.splitext(os.path.basename(scene))[0]
        log = lambda msg: print(f"[{name}] {msg}", file=sys.stderr, flush=True)
        results.append(GATES[args.gate](args, scene, os.path.join(args.out, name + ".pfm"), log))
    tag = args.gate + ("" if args.gate in ("cross", "native") else "-" + args.lookup)
    with open(os.path.join(args.out, f"{tag}.json"), "w") as f:
        json.dump(results, f, indent=1)
    for r in results:
        print(f"{os.path.basename(r['scene'])}: {tag} {'PASS' if r['pass'] else 'FAIL'}"
              f" | {r['summary']}")
    print(f"total {time.perf_counter() - t0:.0f} s; {os.path.join(args.out, tag + '.json')}")
    return 0 if all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
