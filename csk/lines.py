#!/usr/bin/env python3
"""The lines a host writes for each of the fork's styles, counted on the files as they are
against master: the files the fork adds whole, and pbrt's own files by their diff.

A code line is non-blank and does not start with // (# in CMake files) once stripped.
Measurement code is not host code: the hooks of the profiling and duplicate-credit builds
(src/pbrt/util/cskprofile.h, src/pbrt/cpu/oracledups.h) are expanded as the default build
expands them, the lines they touched are clang-formatted with src/pbrt/.clang-format, and
the two headers are listed apart. In a diff against master, lines are compared with
whitespace stripped, as git diff -w:
- replaced: master code lines the fork deletes;
- moved: replaced lines, other than braces, that come back verbatim among the added ones;
- added: the fork's code lines that are not master's, moved ones excluded.
Raw line counts (git diff --numstat's) are given beside them.

csk/lines.json assigns each file the fork changes to a group, by its first matching
pattern, and names each style's groups: the CPU's SPPMIntegrator, whose three lookups share
integrators.cpp; and on --gpu, SPPM (both library styles on one path) and the CK20 hybrid,
each its own files, plus the photon tracing and device they share and their hooks in pbrt's
wavefront files. A renderer adopting a style could delete the replaced lines; this fork
keeps pbrt's own code beside the library's (the CPU's "grid"), so it deletes few.

Usage: csk/lines.py [--rev HEAD] [--json out.json]
"""

import argparse
import collections
import difflib
import fnmatch
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# A hook's expansion in the default build, from its arguments (PBRT_PROFILED's without
# the parentheses that keep it one macro argument)
HOOKS = {"PBRT_PROFILING": lambda a: "", "PBRT_ORACLE_DUPS": lambda a: "",
         "PBRT_PROFILED": lambda a: ",".join(a[1:]).strip(),
         "PBRT_ORACLE_DUPS_VISITOR": lambda a: a[1]}
HOOK_CALL = re.compile(r"\b(" + "|".join(sorted(HOOKS, key=len, reverse=True)) + r")\(")
HOOK_INCLUDE = re.compile(r"#include <pbrt/(util/cskprofile|cpu/oracledups)\.h>\n")
STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], check=True, capture_output=True,
                          text=True).stdout


def code(line, comment):
    s = line.strip()
    return bool(s) and not s.startswith(comment)


def expand_hooks(text):
    """text as the default build compiles it, the lines its hooks touched clang-formatted."""
    text = HOOK_INCLUDE.sub("", text)
    out, touched, i = [], [], 0
    while (m := HOOK_CALL.search(text, i)):
        args, depth, j, start = [], 1, m.end(), m.end()
        while depth:  # to the matching parenthesis, splitting the arguments
            c = text[j]
            if c == '"':
                j = STRING.match(text, j).end() - 1
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == "," and depth == 1:
                args.append(text[start:j])
                start = j + 1
            j += 1
        args.append(text[start:j - 1])
        expansion = HOOKS[m.group(1)](args)
        begin = text.rfind("\n", 0, m.start()) + 1
        end = text.find("\n", j) + 1 or len(text)
        if not expansion and not text[begin:m.start()].strip() and not text[j:end].strip():
            out.append(text[i:begin])  # a hook alone on its lines goes with them
            i = end
            continue
        out.append(text[i:m.start()])
        first = "".join(out).count("\n") + 1
        out.append(expansion)
        touched.append((first, "".join(out).count("\n") + 1))
        i = j
    out.append(text[i:])
    text = "".join(out)
    if not touched:
        return text
    style = os.path.join(REPO, "src", "pbrt", ".clang-format")
    return subprocess.run(["clang-format", f"--style=file:{style}", "--assume-filename=a.cpp",
                           *[f"--lines={a}:{b}" for a, b in touched]], input=text,
                          capture_output=True, text=True, check=True).stdout


def count(old, new, comment):
    """Code lines replaced, moved and added from old to new, and raw counts."""
    a, b = old.split("\n"), new.split("\n")
    sm = difflib.SequenceMatcher(None, [l.strip() for l in a], [l.strip() for l in b],
                                 autojunk=False)
    gone, added = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            gone += [l for l in a[i1:i2] if code(l, comment)]
            added += [l for l in b[j1:j2] if code(l, comment)]
    back = collections.Counter(l.strip() for l in added)
    moved = 0
    for l in gone:  # braces alone are not moved code
        if re.search(r"\w", l) and back[l.strip()] > 0:
            back[l.strip()] -= 1
            moved += 1
    raw = [0, 0]
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            raw[0] += j2 - j1
            raw[1] += i2 - i1
    return {"replaced": len(gone) - moved, "moved": moved, "added": len(added) - moved,
            "raw_added": raw[0], "raw_removed": raw[1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--json")
    args = ap.parse_args()
    spec = json.load(open(os.path.join(HERE, "lines.json")))
    rev = git("rev-parse", "--short", args.rev).strip()
    files = {}
    for line in git("diff", "--name-status", "--no-renames", spec["master"], args.rev, "--",
                    *spec["paths"]).splitlines():
        status, f = line.split("\t")
        group = next(g for g, patterns in spec["groups"].items()
                     if any(fnmatch.fnmatch(f, p) for p in patterns))
        old = "" if status == "A" else git("show", f"{spec['master']}:{f}")
        new = git("show", f"{args.rev}:{f}")
        if group != "measurement":
            new = expand_hooks(new)
        comment = "#" if f.endswith("CMakeLists.txt") else "//"
        files[f] = dict(count(old, new, comment), group=group, new=status == "A")
    out = {"master": spec["master"][:7], "fork": rev, "files": files, "styles": {}}
    for style, groups in spec["styles"].items():
        out["styles"][style] = {k: sum(r[k] for r in files.values() if r["group"] in groups)
                                for k in ("replaced", "moved", "added", "raw_added",
                                          "raw_removed")}

    def row(name, r):
        print(f"| {name} | {r['replaced']} | {r['moved']} | {r['added']} | "
              f"{r['added'] - r['replaced']:+d} | +{r['raw_added']}/-{r['raw_removed']} |")

    head = "| {} | replaced | moved | added | net | raw |\n|---|---|---|---|---|---|"
    print(f"master {out['master']}, fork {rev}; code lines (raw +added/-removed)\n")
    print(head.format("style (its groups)"))
    for style, r in out["styles"].items():
        row(f"{style} ({', '.join(spec['styles'][style])})", r)
    print("\n" + head.format("group: file"))
    for g in spec["groups"]:
        for f, r in files.items():
            if r["group"] == g:
                row(f"{g}: {f}{' (new)' if r['new'] else ''}", r)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
