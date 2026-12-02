"""Pipelines made on first sight in a spin, and whether the early list knew them.

py -3 -I pso-first-sight.py --cache <%LOCALAPPDATA%\\victory\\cache\\pipelines> --dir <S> TAG [TAG ..]

For each run (bench-<TAG>.log + bench-<TAG>.marks.json in --dir):
- host pipeline results ("host pipeline" / "host mesh pipeline" lines) in the first --secs of the spin;
- each mapped by its shader set to the title pipeline keys in known-pipelines.bin, and whether any of
  those keys is in early-pipelines.txt (or, with --more, early-pipelines-more.txt);
- the lag from the latest first bind of a title pipeline with the same shader set to the result
  (lags over 10 s are other title pipelines with the same shaders: printed as "-");
- frames over 50 / 100 ms (the once-a-second "frame times" lines) by what that second made:
  "unlisted" (a pipeline no early key knew), "listed only", "none".
Reads the run's log and the cache's lists only (keys and shader hashes, no title code).
"""
import argparse
import collections
import datetime
import json
import os
import re
import struct

ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAGES = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"]
RESULT = re.compile(r"host (mesh )?pipeline shaders=\[([^\]]*)\]")


def ts(s):
    return datetime.datetime.fromisoformat(s.rstrip("Z")[:26]).timestamp()


def known(cache):
    b = open(os.path.join(cache, "known-pipelines.bin"), "rb").read()
    by_set = collections.defaultdict(list)
    at = 0
    while at + 4 <= len(b):
        size = struct.unpack_from("<I", b, at)[0]
        e = b[at + 4 : at + 4 + size]
        if len(e) < size:
            break
        shaders = frozenset(
            f"{STAGES[e[17 + i * 33]]} {e[18 + i * 33 : 26 + i * 33].hex()}" for i in range(e[16])
        )
        by_set[shaders].append(e[:16].hex())
        at += 4 + size
    return by_set


def listed(cache, more):
    names = ["early-pipelines.txt"] + (["early-pipelines-more.txt"] if more else [])
    keys = set()
    for n in names:
        p = os.path.join(cache, n)
        if os.path.exists(p):
            keys |= {l.strip() for l in open(p) if l.strip()}
    return keys


def run(path, marks, secs, by_set, early, show):
    m = json.load(open(marks))
    a = ts(m["spin_from"])
    binds = {}
    results, bins = [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        line = ANSI.sub("", line)
        if not line.startswith("20"):
            continue
        if "first bind pipeline=" in line:
            mm = re.search(r"pipeline=(\S+) frame=\d+ stage=\"(\w+)\".*hash=(\w+)", line)
            if mm:
                p, stage, h = mm.groups()
                b = binds.setdefault(p, [ts(line[:26]), set()])
                b[1].add(f"{stage} {h}")
            continue
        r = RESULT.search(line)
        if r:
            t = ts(line[:26])
            if a <= t <= a + secs:
                shaders = frozenset(x.strip() for x in r.group(2).split(","))
                keys = by_set.get(shaders, [])
                cands = [b[0] for b in binds.values() if b[1] == set(shaders) and b[0] <= t + 0.0005]
                lag = (t - max(cands)) * 1000 if cands else None
                results.append((t - a, any(k in early for k in keys), lag, r.group(2)))
            continue
        if "frame times:" in line:
            mm = re.search(r"(\d+) over 50 ms, (\d+) over 100", line)
            if mm:
                bins.append((ts(line[:26]) - a, int(mm.group(1)), int(mm.group(2))))
    c = collections.Counter()
    prev = None
    for t, o50, o100 in bins:
        if not (0 < t <= secs + 1):
            prev = t
            continue
        lo = prev if prev is not None else t - 1
        inside = [e for (rt, e, _, _) in results if lo < rt <= t]
        kind = "none" if not inside else ("unlisted" if not all(inside) else "listed only")
        c[kind + " >50"] += o50
        c[kind + " >100"] += o100
        c["all >50"] += o50
        c["all >100"] += o100
        prev = t
    c["results"] = len(results)
    c["results unlisted"] = sum(1 for r in results if not r[1])
    if show:
        for t, e, lag, s in results:
            lag_s = f"{lag:7.1f}" if lag is not None and lag < 10_000 else "      -"
            print(f"  {t:6.2f}s lag {lag_s} ms  {'listed  ' if e else 'unlisted'}  {s[:90]}")
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--secs", type=float, default=30)
    ap.add_argument("--more", action="store_true", help="count early-pipelines-more.txt as listed too")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("tags", nargs="+")
    o = ap.parse_args()
    by_set = known(o.cache)
    early = listed(o.cache, o.more)
    total = collections.Counter()
    for tag in o.tags:
        print(f"== {tag}")
        c = run(
            os.path.join(o.dir, f"bench-{tag}.log"),
            os.path.join(o.dir, f"bench-{tag}.marks.json"),
            o.secs,
            by_set,
            early,
            o.show,
        )
        print("  " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
        total.update(c)
    print("== total  " + ", ".join(f"{k} {v}" for k, v in sorted(total.items())))


if __name__ == "__main__":
    main()
