#!/usr/bin/env python3
"""Runs of the profiling build: this repository's pbrt with the CMake option
PBRT_CSK_PROFILE (src/pbrt/util/cskprofile.h, never in the default build), built in
out/prof/build by c4.build_variant: Release plus -g, with the fork build's settings,
its GPU path included, so no run takes a stale binary. A CPU SPPM render prints one
sppm-prof line an iteration: main-thread seconds by phase (camera, index: pbrt's grid or
the visible points' map, walk, build and gather: photons' passes, reset, count, update,
output) and counts (P visible points, pairs the sum of m, pushed the photons stored, rMin
and rMax); then the library's counters, sppm-prof-total. On --gpu, --stats' kernel
profile also times the library's calls ("CausticsKit: ..." rows, those under 0.1% of the
total in "Other"), with each call's own kernels inside it. SPPM_DUMP=dir writes the
library bench's SPPM datasets (cskprofile.h's SPPMDump).

Usage (CONFIG as timing.py's: scene.pbrt[:WxH[:rho[:iterations]]]):
  run.py build                 bring the build up to date (under csk/bin/heavy)
  run.py cull CONFIG...        photons finds the same pairs (sum of m) at every
                               iteration with the cull on and off (SPPM_PROF_NOCULL=1)
  run.py regions --lookup L [--env K=V ...] [--untimed] CONFIG...
                               one render per config, its sppm-prof lines in --out as JSON,
                               and a summary. Phase seconds are wall times, so it runs only
                               under csk/bin/timing, on an up-to-date build; --untimed
                               (counts only) builds first and runs anywhere.
Renders use seed 0 and default threads.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
from timing import parse_config, require_timing_session, variant  # noqa: E402
from c4 import build_variant, check_fresh  # noqa: E402  (timing.py put csk/c4 on the path)


def render(pbrt, cfg, lookup, env):
    """A render's sppm-prof lines: one per iteration, and the total."""
    path = variant(cfg["scene"], lookup, cfg["res"], cfg["rho"], cfg["iterations"])
    film = f"{os.path.splitext(os.path.basename(cfg['scene']))[0]}-{lookup}.exr"
    try:
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([pbrt, "--quiet", "--seed", "0", "--outfile",
                                os.path.join(d, film), path], capture_output=True,
                               text=True, env=dict(os.environ, **env))
    finally:
        os.remove(path)
    if r.returncode:
        sys.exit(f"{pbrt} {cfg['spec']} failed:\n{r.stdout}{r.stderr}")
    lines = r.stderr.splitlines()
    iters = [json.loads(l[len("sppm-prof "):]) for l in lines if l.startswith("sppm-prof {")]
    total = [json.loads(l[len("sppm-prof-total "):]) for l in lines
             if l.startswith("sppm-prof-total ")]
    if not iters or not total:
        sys.exit(f"{pbrt} printed no sppm-prof lines: not the profiling build")
    return iters, total[0]


def cull(pbrt, configs):
    ok = True
    for cfg in configs:
        on, _ = render(pbrt, cfg, "photons", {})
        off, _ = render(pbrt, cfg, "photons", {"SPPM_PROF_NOCULL": "1"})
        pairs = [i["pairs"] for i in on]
        same = pairs == [i["pairs"] for i in off] and sum(pairs) > 0
        kept = sum(i["pushed"] for i in on) / max(1, sum(i["pushed"] for i in off))
        print(f"{cfg['spec']}: cull {'PASS' if same else 'FAIL'} | {len(on)} iterations, "
              f"pairs {sum(pairs):.0f} on, {sum(i['pairs'] for i in off):.0f} off; the cull "
              f"stores {kept:.1%} of the photons")
        ok &= same
    return 0 if ok else 1


def regions(pbrt, configs, args):
    env = dict(e.split("=", 1) for e in args.env)
    tag = "-".join(k.lower() for k in env) or "default"
    os.makedirs(args.out, exist_ok=True)
    for cfg in configs:
        iters, total = render(pbrt, cfg, args.lookup, env)
        name = f"{os.path.splitext(os.path.basename(cfg['scene']))[0]}-{args.lookup}-{tag}"
        with open(os.path.join(args.out, name + ".json"), "x") as f:
            json.dump({"config": cfg["spec"], "lookup": args.lookup, "env": env,
                       "untimed": args.untimed, "iters": iters, "total": total}, f)
        sec = {}
        for it in iters:
            for k, v in it["seconds"].items():
                sec[k] = sec.get(k, 0) + v
        print(name, "iterations", len(iters), "P(it1)", iters[0]["P"],
              "pairs", sum(i["pairs"] for i in iters),
              "pushed", sum(i.get("pushed", 0) for i in iters),
              {k: round(v, 3) for k, v in sorted(sec.items())},
              {k: total[k] for k in ("device.dispatches", "photon_map.deposits")})
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("build", "cull", "regions"))
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--lookup", choices=("grid", "visiblepoints", "photons"))
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--untimed", action="store_true")
    ap.add_argument("--like", default=os.path.join(REPO, "build", "pbrt"),
                    help="the fork build whose settings the profiling build takes")
    ap.add_argument("--dir", default=os.path.join(REPO, "out", "prof", "build"))
    ap.add_argument("--out", default=os.path.join(REPO, "out", "prof", "runs"))
    args = ap.parse_args()
    if args.mode == "regions" and not args.lookup:
        ap.error("regions needs --lookup")
    timed = args.mode == "regions" and not args.untimed
    if timed:
        require_timing_session("run.py regions")
    pbrt = build_variant("PBRT_CSK_PROFILE", args.dir, args.like, gpu=True,
                         defs=("-DCMAKE_CXX_FLAGS=-g",), build_it=not timed)
    if not os.path.isfile(pbrt):
        sys.exit(f"no {pbrt}: run.py build first")
    check_fresh(pbrt)
    configs = [parse_config(c) for c in args.configs]
    if args.mode == "cull":
        return cull(pbrt, configs)
    return regions(pbrt, configs, args) if args.mode == "regions" else 0


if __name__ == "__main__":
    sys.exit(main())
