#!/usr/bin/env python3
"""Timings of the fork's SPPM lookups against upstream, on an idle machine.

Arms: A = master (build-master/pbrt, the scene as it is), B = grid, C = visiblepoints,
D = photons (this fork's pbrt, the scene with its lookup). A config is a scene at a
resolution, photons per pixel rho (photonsperiteration = rho x pixels; pbrt's default is
rho = 1) and iterations; each gets sibling variants, <scene>.csk-<arm>-<pid>.pbrt, deleted
afterwards. Every run is one process, `pbrt --quiet --seed 0 --outfile <tmp>.exr` at
default threads, so all arms do the same camera and photon work; its time is the EXR's
renderTimeSeconds (pbrt's progress.ElapsedSeconds(): it excludes parsing and the BVH
build), beside the wall time around os.wait4 and its rusage.

Protocol, declared before measuring:
- run under csk/bin/timing (the exclusive CPU lock and an idle wait); the script
  refuses otherwise. Before each run, a 2 s /proc/stat sample must show under 5 % busy, and
  no foreign pbrt, ninja, cc1plus, ld, ctest, csk_bench, c4.py or timing.py may run; else
  it waits. During each run, the CPU time others took (all CPUs' busy time in /proc/stat
  over the run, less the run's own utime and stime) must stay under 5 % of wall x CPUs:
  else its round is discarded, kept in the JSON and the report, and run again in the same
  order.
- per config, one discarded warm-up of each arm, then rounds in Williams' 4x4 balanced
  Latin square (ABDC, BCAD, CDBA, DACB), which balances first-order carryover (Williams
  1949) over whole squares only: so there are two looks, after 4 and after 8 rounds, and
  the session stops at 4 if visiblepoints/grid's one-sided test decides there.
- statistics on per-round paired log ratios X/grid, with Student's t (df = rounds - 1) and
  Holm's procedure across the configs of a run, per family. The two looks share one
  one-sided level per direction, ALPHA (Pocock 1977's constant nominal level), for the stop
  and the verdicts, so a verdict on equal arms comes 5 % of the time per direction:
  - T0, grid against master (the same code; bitwise at one thread): fails where the Holm-
    adjusted two-sided p < 0.01;
  - the noise floor h: the median over rounds of |master/grid - 1|;
  - visiblepoints, the visible-points style, against grid, pbrt's own: "faster or equal"
    where the one-sided test for slower is not significant after Holm (at ALPHA) and the
    median ratio is <= 1 + h; "faster" where the one-sided test for faster is, after Holm;
    "slower" where the one for slower is; otherwise "undecided";
  - photons against grid and against visiblepoints: the same, reported (no gate).
Each binary's resolved libcausticskit and build-id, the commits, compiler, AC state,
platform_profile and governor go into the JSON with every run.

Usage: timing.py run --out out/timing/final.json CONFIG...
       timing.py check CONFIG...   (one render per arm, untimed: the harness works)
       timing.py report out/timing/final.json
CONFIG: scene.pbrt[:WxH[:rho[:iterations]]], e.g. csk/c4/scenes/caustic-glass.pbrt:512x512:1:64
"""

import argparse
import fcntl
import fractions
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "c4"))
from c4 import MARK_ENV, check_fresh, check_signature, t_pvalue, t_quantile  # noqa: E402

ARMS = {"A": "master", "B": "grid", "C": "visiblepoints", "D": "photons"}
WILLIAMS = ("ABDC", "BCAD", "CDBA", "DACB")
FOREIGN = {"pbrt", "ninja", "cc1plus", "ld", "ctest", "csk_bench"}
GATE = os.path.join(REPO, "out", "gate.lock")
IDLE = 0.05  # the busy share of all CPUs others may take, before and during a run
# The one-sided level per look and direction that gives P(verdict | equal arms) = 0.05 per
# direction over looks at 4 and 8 rounds, for Student's t on the paired log ratios: by
# simulation (4*10^5 nulls: 0.0495 and 0.0498); Pocock's normal-theory level is 0.0304.
ALPHA = 0.0287


def variant(scene, arm, res, rho, iters):
    """The sibling scene for an arm; the caller deletes it."""
    text = open(scene).read()

    def sub(name, value):
        nonlocal text
        text, n = re.subn(rf'("integer {name}"\s*\[\s*)\d+(\s*\])',
                          lambda m: f"{m.group(1)}{value}{m.group(2)}", text)
        return n

    if text.count('Integrator "sppm"') != 1:
        sys.exit(f'{scene}: needs exactly one Integrator "sppm"')
    if res and (sub("xresolution", res[0]) != 1 or sub("yresolution", res[1]) != 1):
        sys.exit(f"{scene}: needs one xresolution and one yresolution")
    if iters and sub("pixelsamples", iters) != 1:
        sys.exit(f"{scene}: needs one pixelsamples")
    w, h = (int(re.search(rf'"integer {k}resolution"\s*\[\s*(\d+)', text).group(1))
            for k in "xy")
    params = ""
    if rho is not None and sub("photonsperiteration", round(rho * w * h)) == 0:
        params += f' "integer photonsperiteration" [ {round(rho * w * h)} ]'
    if arm != "master":
        params += f' "string lookup" [ "{arm}" ]'
    text = text.replace('Integrator "sppm"', 'Integrator "sppm"' + params)
    path = f"{os.path.splitext(scene)[0]}.csk-{arm}-{os.getpid()}.pbrt"
    with open(path, "x") as f:
        f.write(text)
    return path


def exr_float(path, name):
    """A float attribute from an OpenEXR header (OpenEXR's file layout: magic and version,
    then attributes as name, NUL, type, NUL, size and value, until an empty name)."""
    with open(path, "rb") as f:
        data = f.read(1 << 16)
    assert data[:4] == b"\x76\x2f\x31\x01", path
    i = 8
    while data[i] != 0:
        j = data.index(b"\0", i)
        k = data.index(b"\0", j + 1)
        size = struct.unpack_from("<i", data, k + 1)[0]
        if data[i:j] == name.encode() and data[j + 1:k] == b"float":
            return struct.unpack_from("<f", data, k + 5)[0]
        i = k + 5 + size
    sys.exit(f"{path}: no {name}")


def busy_seconds():
    """All CPUs' busy seconds so far: /proc/stat's user to steal, less idle and iowait."""
    v = list(map(int, open("/proc/stat").readline().split()[1:9]))
    return (sum(v) - v[3] - v[4]) / os.sysconf("SC_CLK_TCK")


def busy(seconds=2.0):
    def snap():
        v = list(map(int, open("/proc/stat").readline().split()[1:]))
        return sum(v), v[3] + v[4]
    t0, i0 = snap()
    time.sleep(seconds)
    t1, i1 = snap()
    return 1 - (i1 - i0) / max(1, t1 - t0)


def foreign():
    """Heavy processes other than this one (between runs it has no children). Only running
    Pythons count for c4.py and timing.py: shells and heavy wrappers that merely wait at
    the gate name them too."""
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            comm = open(f"/proc/{pid}/comm").read().strip()
            cmd = open(f"/proc/{pid}/cmdline").read().replace("\0", " ")
        except OSError:
            continue
        if int(pid) != os.getpid() and (comm in FOREIGN or comm.startswith("python") and
                                        ("c4.py" in cmd or "timing.py" in cmd)):
            found.append(f"{pid} {comm}")
    return found


def require_timing_session(what):
    """Exits unless csk/bin/timing holds the gate, which it holds exclusively."""
    with open(GATE) as g:
        try:
            fcntl.flock(g, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return
    sys.exit(f"run {what} under csk/bin/timing")


def wait_idle(log):
    t0 = time.time()
    while True:
        b, f = busy(), foreign()
        if b < IDLE and not f:
            return b
        if time.time() - t0 > 60:
            log(f"waiting for idle: busy {b:.1%}, {f}")
            t0 = time.time()


def run(pbrt, scene, tmp):
    """One timed process: renderTimeSeconds, wall seconds, rusage, and the CPU seconds
    others took meanwhile."""
    out = os.path.join(tmp, "out.exr")
    b0 = busy_seconds()
    t0 = time.perf_counter()
    p = subprocess.Popen([pbrt, "--quiet", "--seed", "0", "--outfile", out, scene],
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, status, ru = os.wait4(p.pid, 0)
    wall = time.perf_counter() - t0
    foreign_cpu = busy_seconds() - b0 - ru.ru_utime - ru.ru_stime
    err = p.stderr.read().decode()
    p.stderr.close()
    if status:
        sys.exit(f"{pbrt} {scene} failed:\n{err}")
    r = {"render": exr_float(out, "renderTimeSeconds"), "wall": wall, "utime": ru.ru_utime,
         "stime": ru.ru_stime, "maxrss_kb": ru.ru_maxrss, "minflt": ru.ru_minflt,
         "nvcsw": ru.ru_nvcsw, "nivcsw": ru.ru_nivcsw, "foreign_cpu_s": foreign_cpu}
    os.remove(out)
    return r


def shell(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def machine(binaries):
    def read(p):
        try:
            return open(p).read().strip()
        except OSError:
            return None
    m = {"kernel": platform.release(), "gcc": shell("gcc", "--version").split("\n")[0],
         "ac_online": read("/sys/class/power_supply/AC/online"),
         "platform_profile": read("/sys/firmware/acpi/platform_profile"),
         "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
         "load": os.getloadavg(), "fork_commit": shell("git", "-C", REPO, "rev-parse", "HEAD"),
         "binaries": {}}
    for name, b in binaries.items():
        lib = re.search(r"libcausticskit\S* => (\S+)", shell("ldd", b))
        ids = {}
        for f in (b, lib.group(1) if lib else None):
            if f:
                bid = re.search(r"Build ID: (\w+)", shell("readelf", "-n", f))
                ids[f] = bid.group(1) if bid else None
        m["binaries"][name] = {"path": os.path.abspath(b), "libcausticskit": lib and
                               os.path.realpath(lib.group(1)), "build_ids": ids}
    return m


def parse_config(c):
    parts = c.split(":")
    res = tuple(map(int, parts[1].split("x"))) if len(parts) > 1 and parts[1] else None
    rho = float(fractions.Fraction(parts[2])) if len(parts) > 2 and parts[2] else None  # e.g. 1/4
    iters = int(parts[3]) if len(parts) > 3 and parts[3] else None
    return {"spec": c, "scene": os.path.abspath(parts[0]), "res": res, "rho": rho,
            "iterations": iters}


def iterations(cfg):
    """A config's SPPM iterations: its own, else the scene's pixelsamples, as SPPM runs one
    iteration a sample (integrators.cpp 2832; samplers.cpp's default is 16)."""
    m = re.search(r'"integer pixelsamples"\s*\[\s*(\d+)', open(cfg["scene"]).read())
    return cfg["iterations"] or (int(m.group(1)) if m else 16)


def config_runs(args, cfg, check, log):
    scene, tmp = cfg["scene"], tempfile.mkdtemp(prefix="csk-timing-")
    paths = {}
    try:
        for k, arm in ARMS.items():
            paths[k] = variant(scene, arm, cfg["res"], cfg["rho"], cfg["iterations"])
        bins = {k: args.master if k == "A" else args.fork for k in ARMS}
        for k in "BCD":  # the intended lookup runs, in a default build
            r = subprocess.run([args.fork, "--quiet", "--stats", "--seed", "0", "--outfile",
                                os.path.join(tmp, "s.exr"), paths[k]], capture_output=True,
                               text=True, env=MARK_ENV)
            if r.returncode:
                sys.exit(r.stdout + r.stderr)
            check_signature(args.fork, r.stdout + r.stderr, ARMS[k])
        if check:
            return {ARMS[k]: run(bins[k], paths[k], tmp)["render"] for k in ARMS}
        rounds, discarded = [], []
        for k in "ABDC":
            wait_idle(log)
            run(bins[k], paths[k], tmp)  # warm-up, discarded
        while len(rounds) < args.rounds:
            order = WILLIAMS[len(rounds) % 4]
            rnd = {}
            for k in order:
                b = wait_idle(log)
                rnd[ARMS[k]] = dict(run(bins[k], paths[k], tmp), busy_before=b)
            loaded = [a for a, r in rnd.items()
                      if r["foreign_cpu_s"] > IDLE * r["wall"] * os.cpu_count()]
            if loaded:
                discarded.append({"order": order, "runs": rnd, "loaded": loaded})
                log(f"round {len(rounds) + 1} {order} discarded: others' CPU during {loaded}")
                continue
            rounds.append({"order": order, "runs": rnd})
            log(f"round {len(rounds)} {order}: " + ", ".join(
                f"{a} {r['render']:.3f}" for a, r in rnd.items()))
            if len(rounds) % 4 == 0 and decides(rounds):  # whole squares only
                break
        return {"rounds": rounds, "discarded": discarded}
    finally:
        for p in paths.values():
            os.remove(p)
        os.rmdir(tmp) if not os.listdir(tmp) else None


def log_ratios(rounds, a, b):
    return np.array([math.log(r["runs"][a]["render"] / r["runs"][b]["render"]) for r in rounds])


def t_test(x):
    """Mean, its 95% t-interval and one- and two-sided p-values for the mean of x."""
    n = len(x)
    m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(n))
    t = m / se if se > 0 else (0.0 if m == 0 else math.copysign(math.inf, m))
    p2 = float(t_pvalue(t, n - 1))
    half = float(t_quantile(0.05, n - 1)) * se
    return {"mean": m, "ci95": [m - half, m + half], "p_two": p2,
            "p_greater": p2 / 2 if t > 0 else 1 - p2 / 2,
            "p_less": p2 / 2 if t < 0 else 1 - p2 / 2}


def decides(rounds):
    t = t_test(log_ratios(rounds, "visiblepoints", "grid"))
    return min(t["p_greater"], t["p_less"]) < ALPHA


def holm(ps):
    """Holm-adjusted p-values, in the given order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def report(data):
    rows = []
    for c in data["configs"]:
        rounds = c["rounds"]
        med = {a: float(np.median([r["runs"][a]["render"] for r in rounds])) for a in ARMS.values()}
        h = float(np.median([abs(r["runs"]["master"]["render"] / r["runs"]["grid"]["render"] - 1)
                             for r in rounds]))
        row = {"config": c["spec"], "rounds": len(rounds), "median_s": med, "h": h, "pairs": {},
               "discarded_rounds": len(c.get("discarded", []))}
        for a, b in (("master", "grid"), ("visiblepoints", "grid"), ("photons", "grid"),
                     ("photons", "visiblepoints")):
            x = log_ratios(rounds, a, b)
            t = t_test(x)
            row["pairs"][f"{a}/{b}"] = dict(t, median_ratio=float(np.exp(np.median(x))),
                                            min_ratio=float(np.exp(x.min())),
                                            max_ratio=float(np.exp(x.max())))
        iters = iterations(c)
        row["per_arm"] = {a: {"maxrss_mb": max(r["runs"][a]["maxrss_kb"] for r in rounds) / 1024,
                              "minflt_per_iteration": float(np.median(
                                  [r["runs"][a]["minflt"] for r in rounds])) / iters,
                              "cpu_utilisation": float(np.median(
                                  [(r["runs"][a]["utime"] + r["runs"][a]["stime"]) /
                                   (r["runs"][a]["wall"] * os.cpu_count()) for r in rounds]))}
                          for a in ARMS.values()}
        rows.append(row)
    t0 = holm([r["pairs"]["master/grid"]["p_two"] for r in rows])
    for pair in ("visiblepoints/grid", "photons/grid", "photons/visiblepoints"):
        slower = holm([r["pairs"][pair]["p_greater"] for r in rows])
        faster = holm([r["pairs"][pair]["p_less"] for r in rows])
        for r, s, f in zip(rows, slower, faster):
            p = r["pairs"][pair]
            p["holm_p_slower"], p["holm_p_faster"] = s, f
            p["verdict"] = ("faster" if f < ALPHA else "slower" if s < ALPHA else
                            "faster or equal" if p["median_ratio"] <= 1 + r["h"] else
                            "undecided")
    for r, p in zip(rows, t0):
        r["pairs"]["master/grid"]["holm_p"] = p
        r["T0"] = "pass" if p >= 0.01 else "FAIL"
    print("| config | rounds (discarded) | master s | grid s | vp/grid (95% CI) | verdict | "
          "photons/grid (95% CI) | verdict | T0 | h |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        v, ph = r["pairs"]["visiblepoints/grid"], r["pairs"]["photons/grid"]
        ci = lambda p: f"{math.exp(p['mean']):.3f} ({math.exp(p['ci95'][0]):.3f}-" \
                       f"{math.exp(p['ci95'][1]):.3f})"
        print(f"| {r['config']} | {r['rounds']} ({r['discarded_rounds']}) | "
              f"{r['median_s']['master']:.3f} | "
              f"{r['median_s']['grid']:.3f} | {ci(v)} | {v['verdict']} | {ci(ph)} | "
              f"{ph['verdict']} | {r['T0']} | {r['h']:.3f} |")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("run", "check", "report"))
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--master", default=os.path.join(REPO, "build-master", "pbrt"))
    ap.add_argument("--fork", default=os.path.join(REPO, "build", "pbrt"))
    ap.add_argument("--out")
    ap.add_argument("--rounds", type=int, choices=(4, 8), default=8,
                    help="at most; 4 is one look")
    args = ap.parse_args()
    log = lambda msg: print(f"[timing {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr,
                            flush=True)
    if args.mode == "report":
        data = json.load(open(args.configs[0]))
        data["report"] = report(data)
        with open(args.configs[0], "w") as f:
            json.dump(data, f, indent=1)
        return 0
    check_fresh(args.fork)
    configs = [parse_config(c) for c in args.configs]
    if args.mode == "check":
        for c in configs:
            print(c["spec"], config_runs(args, c, True, log))
        return 0
    require_timing_session("timing.py")
    data = {"started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "machine": machine({"master": args.master, "fork": args.fork}), "configs": []}
    for c in configs:
        log(f"config {c['spec']}")
        data["configs"].append(dict(c, **config_runs(args, c, False, log)))
        with open(args.out, "w") as f:  # after each config, so a stopped session keeps them
            json.dump(data, f, indent=1)
    data["machine_after"] = machine({})
    data["report"] = report(data)
    with open(args.out, "w") as f:
        json.dump(data, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
