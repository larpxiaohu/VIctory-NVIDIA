"""turn-attr.py (perf squad, member turn3, 30 Nov 2026): what is present in the spin seconds that hold long frames.

    py -3 -I turn-attr.py [--dir DIR] [--tags a,b,...] [--auto] [--list N] [--json OUT]

  --dir   the folder with bench-<tag>.log / .marks.json / .json (run env) / mem-<tag>.csv (default: the script's own
          folder if it holds bench logs, else the folder named by the environment variable VICTORY_BENCH_DIR).
  --tags  the runs to read; --auto: every run in DIR with VICTORY_SLOT_EVICT=0 (the run's env file, or started after
          00:18 on 30 Nov when the launcher passes it), a spin window, state alive, the stable watchdog marker.
  --list  print the N worst spin seconds of each run with their candidate causes (default 0).

A bin is one of the layer's once-a-second "frame times" lines: it covers (previous line, this line]. Per-second
stat lines printed with it (same instant) are joined to it; single events (first binds, host pipeline results,
textures admitted over the room line, ...) go to the first bin ending at or after them; cumulative counters
(new memory waited for, both lines) are differenced and their delta goes to the bin holding the midpoint of the
two lines; the working-set watch line covers the second before it (midpoint ts-0.5); mem csv samples are weighted
by overlap (like forensics_cohort.py).

Seconds since onset: the last of the marks' `spin_onsets` (bench-perf.ps1 turnEvery) at or before the bin, else
`spin_from`. Phase "held" while the stick is held (turnHold s after the onset, the whole spin for one-hold runs).

Causes (a feature is PRESENT in a bin when it exceeds the 90th percentile of the same run's quiet spin bins, the
bins without a frame over 50 ms, and its floor; a group is present when any of its features is):
  pipelines  first-bind stage lines, host PSO results, shader translations, draws dropped while N pipelines made
  streaming  detiling MB/frame, texture refresh ms/frame, textures admitted over the room line, textures updated
             with no room, room refusals, texture readbacks landed, buffers' host copies put on the card
  relay      the relay thread's landing ms/frame, the landing line's unitemized "rest"
  sweep      the submitting thread's "heaps' records and what is swept", settles for a synchronous submission or
             present (the forced WHY_SYNC drain is counted there), waiting for flights
  faults     victory hard faults/s (mem csv), and pages into the working set (ws watch, VICTORY_WS_WATCH=1)
  resident   ms spent in MakeResident / waiting for mappings in the second (both cumulative lines, differenced)
  fg         frame generation: longest present call, presents with FG off, Streamline frame timer resets
Shares are of long frames (a bin's >50 or >100 count): the share of long frames in bins where the cause is present,
beside the share of quiet spin bins where it is present (its base rate). "none" = long frames in bins with no cause.
The excess (long share - quiet rate) ranks the causes; co-occurrence is not cause.
"""
import bisect
import csv
import datetime
import json
import os
import re
import statistics
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
# The bench folder when neither --dir nor the script's own folder has the logs (no default: it is a local path).
DEFAULT_S = os.environ.get("VICTORY_BENCH_DIR")

FT = re.compile(r"frame times: (\d+) frames, median ([\d.]+) ms, p95 [\d.]+, p99 [\d.]+, longest ([\d.]+); (\d+) over 50 ms, (\d+) over 100 ms")
# Per-second stat lines: (text that marks the line, keys, regex). From forensics_cohort.py, with additions.
STATS = [
    ("preparing per frame, the submitting thread:", "prep ask refresh flightwait sw heapwait",
     r"([\d.]+) ms in its submissions: ([\d.]+) asking the write watch .*?refreshes ([\d.]+) in .*?([\d.]+) waiting for flights, ([\d.]+) the heaps.*?at the end ([\d.]+) waiting"),
    ("landing per frame (VICTORY_LAND=", "pick merge readback resid",
     r"which pieces to fetch ([\d.]+).*?merging what was fetched ([\d.]+).*?read-backs and lists ([\d.]+), the title told [\d.]+, the rest ([\d.]+)"),
    ("the relay per frame (VICTORY_RELAY=", "cardwait fetch land",
     r"thread waited ([\d.]+) ms for the card.*?and ([\d.]+) ms for fetches.*?was ([\d.]+) ms landing"),
    ("of the waiting for the card in settles, per frame", "sync listwait",
     r"synchronous submission or present ([\d.]+) ms.*?lists in the air ([\d.]+)"),
    ("texture detiling per frame:", "detms detmb", r"on the PC ([\d.]+) ms for ([\d.]+) MB"),
    ("texture refreshes per frame, all threads:", "tex", r"all threads: ([\d.]+) ms"),
    ("the card's clock per frame:", "idle cpuidle cardstand",
     r"nothing of ours queued ([\d.]+) ms.*?\), ([\d.]+) ms of that.*?waiting for the card ([\d.]+) ms"),
    ("DLSS Frame Generation, time per frame:", "fgbefore present presmax",
     r"presenting thread ([\d.]+) ms before the present call, ([\d.]+) ms in it \(the longest ([\d.]+) ms\)"),
    ("DLSS Frame Generation:", "fgon fgoff shown", r"(\d+) presents with it on, (\d+) off, (\d+) frames shown"),
    # Diagnostics builds only (copystat.rs:1233): the title's recording threads waiting for host pipelines being
    # made (pipeline/make.rs:578, up to VICTORY_PIPELINE_WAIT_MS=500 a frame; compute pipelines made on the asker).
    ("recording per frame (", "reccalls recms pwait",
     r"\): ([\d.]+) list calls ([\d.]+) ms \(all recording threads\); ([\d.]+) ms waiting for pipelines"),
]
STATS = [(s, k.split(), re.compile(r)) for s, k, r in STATS]
EVENTS = {
    "bind": re.compile(r"pipeline: first bind pipeline"),
    "pso": re.compile(r"pipeline::host: host (?:mesh |compute |graphics )?pipeline shaders="),
    "shader": re.compile(r"pipeline: shader translated"),
    "admit": re.compile(r"a first host texture was admitted just over the room line"),
    "noroom": re.compile(r"although the card has no room for new ones"),
    "texback": re.compile(r"texture readback landed"),
    "hostcopy": re.compile(r"a buffer's host copy is in the card's memory"),
    "reset": re.compile(r"Frame rate over .*reseting frame timer"),
}
MAKING = re.compile(r"without a host pipeline \((\d+) being made\)")
CUM = re.compile(r"(new card memory waited for until it is mapped|new memory waited for) \(VICTORY_WAIT_RESIDENT=0: not\), since the start: (\d+) times, ([\d.]+) ms, the longest ([\d.]+) ms")
WS = re.compile(r"ws watch: pages into the working set this second pages=(\d+) lost=(\d+) top=(.*)$")
SITES = re.compile(r"by the line that asked \(VICTORY_RESIDENT_SITES\) sites=(.*)$")
SITE_ITEM = re.compile(r"(resident|mapped) (\S+?):(\d+) on (.+?): (\d+) times ([\d.]+) ms")
ROOM = re.compile(r"texture queue's room:.*?= (\d+) MB against a line of (\d+) MB")

PER_FRAME = set("prep ask refresh flightwait sw heapwait pick merge readback resid cardwait fetch land sync listwait "
                "detms detmb tex idle cpuidle cardstand fgbefore present reccalls recms pwait".split())
# Floors are per second (per-frame stats x frames in the bin).
GROUPS = {
    "pipelines": [("bind", 1), ("pso", 1), ("shader", 1), ("making", 1), ("pwait", 20)],
    "streaming": [("detmb", 15), ("tex", 30), ("admit", 1), ("noroom", 1), ("refused", 1), ("texback", 1), ("hostcopy", 1)],
    "relay": [("land", 30), ("resid", 15)],
    "sweep": [("sw", 10), ("sync", 15), ("flightwait", 15)],
    "faults": [("hard", 5), ("ws", 500)],
    "resident": [("res_ms", 20)],
    "fg": [("presmax", 5), ("fgoff", 1)],  # Streamline's frame-timer reset is an EFFECT of a >100 ms frame: listed, not a cause
}
FEATS = [f for g in GROUPS.values() for f, _ in g]

_base = {}


def ts_of(line):
    """Epoch seconds of a log line's leading UTC stamp, or None."""
    if len(line) < 27 or line[4] != "-" or line[10] != "T":
        return None
    head = line[:19]
    b = _base.get(head)
    if b is None:
        try:
            b = datetime.datetime.fromisoformat(head).replace(tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            return None
        _base[head] = b
    frac = line[19:27]
    try:
        return b + (float(frac.rstrip("Z")) if frac.startswith(".") else 0.0)
    except ValueError:
        return b


def iso(s):
    s = s.replace("Z", "+00:00")
    if "." in s:
        a, rest = s.split(".", 1)
        digits = re.match(r"\d+", rest).group(0)
        s = a + "." + digits[:6].ljust(6, "0") + rest[len(digits):]
    d = datetime.datetime.fromisoformat(s)
    if d.tzinfo is None:
        d = d.replace(tzinfo=datetime.timezone.utc)
    return d.timestamp()


def load_json(p):
    try:
        return json.load(open(p, encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def inventory(S, since="2026-11-29T23:28"):
    """SLOT_EVICT=0 runs with a spin; by default only those started on the healthy PC (after 23:28 on 29 Nov)."""
    out = []
    for name in sorted(os.listdir(S)):
        if not (name.startswith("bench-") and name.endswith(".marks.json")):
            continue
        tag = name[6:-11]
        m = load_json(os.path.join(S, name))
        if not m or not m.get("spin_from") or not m.get("spin_to") or m.get("state") != "alive":
            continue
        env = load_json(os.path.join(S, f"bench-{tag}.json")) or {}
        if isinstance(env, dict) and "env" in env and isinstance(env["env"], dict):
            env = env["env"]
        if m.get("started", "") < since:
            continue
        ev = str(env.get("VICTORY_SLOT_EVICT", ""))
        if not (ev == "0" or (m.get("started", "") >= "2026-11-30T00:18" and ev != "1")):
            continue
        log = os.path.join(S, f"bench-{tag}.log")
        if not os.path.exists(log):
            continue
        with open(log, "rb") as fh:
            if b"hang watchdog: no fatal (loop 1)" not in fh.read():
                continue
        out.append(tag)
    return out


def read_run(S, tag):
    m = load_json(os.path.join(S, f"bench-{tag}.marks.json"))
    if not m or not m.get("spin_from"):
        raise ValueError("no marks or no spin window")
    env = load_json(os.path.join(S, f"bench-{tag}.json")) or {}
    if isinstance(env, dict) and isinstance(env.get("env"), dict):
        env = env["env"]
    win = {}
    for w, a, b in (("game", "game_from", "game_to"), ("spin", "spin_from", "spin_to")):
        if m.get(a) and m.get(b):
            win[w] = (iso(m[a]), iso(m[b]))
    lo = min(a for a, _ in win.values()) - 3
    hi = max(b for _, b in win.values()) + 3
    onsets = [iso(x) for x in (m.get("spin_onsets") or [])] or [win["spin"][0]]
    hold = None
    if m.get("spin_onsets"):
        hold = float(m.get("turn_hold") or m.get("turnHold") or 12)
    bins, stats, events, cums, wss, sites = [], [], [], {}, [], []
    started = m.get("started", "")[:4]
    for raw in open(os.path.join(S, f"bench-{tag}.log"), encoding="utf-8", errors="replace"):
        if started not in raw[:40]:
            continue
        line = ANSI.sub("", raw.rstrip("\r\n"))
        ts = ts_of(line)
        if ts is None or ts < lo or ts > hi:
            continue
        a = FT.search(line)
        if a:
            n, med, mx, o50, o100 = a.groups()
            bins.append({"end": ts, "n": int(n), "med": float(med), "mx": float(mx), "o50": int(o50), "o100": int(o100)})
            continue
        hit = False
        for s, keys, rx in STATS:
            if s in line:
                q = rx.search(line)
                if q:
                    stats.append((ts, dict(zip(keys, map(float, q.groups())))))
                hit = True
                break
        if hit:
            continue
        c = CUM.search(line)
        if c:
            kind = "mapped" if c.group(1).startswith("new card") else "resident"
            cums.setdefault(kind, []).append((ts, int(c.group(2)), float(c.group(3)), float(c.group(4))))
            continue
        w = WS.search(line)
        if w:
            wss.append((ts, int(w.group(1)), int(w.group(2)), w.group(3)))
            continue
        st = SITES.search(line)
        if st:
            sites.append((ts, st.group(1)))
            continue
        q = MAKING.search(line)
        if q:
            events.append((ts, "making", int(q.group(1))))
            continue
        q = ROOM.search(line)
        if q:
            events.append((ts, "overroom", int(q.group(1)) - int(q.group(2))))
            continue
        if "refused" in line and "room" in line:
            events.append((ts, "refused", 1))
            continue
        for k, rx in EVENTS.items():
            if rx.search(line):
                events.append((ts, k, 1))
                break
    ends = [b["end"] for b in bins]

    def bin_at(ts):
        i = bisect.bisect_left(ends, ts)
        return i if i < len(bins) else None

    for ts, d in stats:
        if "pwait" in d:
            # Every 5 s, per frame over those 5 s: the same value (x 30 frames/s as per second) on each bin it covers.
            for b in bins:
                if ts - 5.0 < b["end"] <= ts + 0.5:
                    b.update({"pwait": d["pwait"] * 30.0, "recms": d["recms"] * 30.0})
            continue
        i = bisect.bisect_left(ends, ts)
        cand = [j for j in (i - 1, i) if 0 <= j < len(bins)]
        if cand:
            j = min(cand, key=lambda j: abs(ends[j] - ts))
            if abs(ends[j] - ts) < 0.18:
                # The lines say "per frame": a second with fewer (longer) frames shows larger per-frame numbers for
                # the same work. Kept per SECOND here (x frames in the bin), so a long second is not charged with
                # the frame count's own inflation (relay landing 13 -> 20 ms/frame was almost all of that).
                n = bins[j]["n"] or 1
                bins[j].update({k: (v * n if k in PER_FRAME else v) for k, v in d.items()})
    for ts, k, v in events:
        i = bin_at(ts)
        if i is None:
            continue
        if k in ("making", "overroom"):
            bins[i][k] = max(bins[i].get(k, v), v)
        else:
            bins[i][k] = bins[i].get(k, 0) + v
    for kind, rows in cums.items():
        for (t0, n0, ms0, mx0), (t1, n1, ms1, mx1) in zip(rows, rows[1:]):
            if n1 < n0:
                continue
            i = bin_at((t0 + t1) / 2)
            if i is None:
                continue
            b = bins[i]
            b["res_ms"] = b.get("res_ms", 0.0) + (ms1 - ms0)
            b["res_n"] = b.get("res_n", 0) + (n1 - n0)
            if mx1 > mx0:
                b["res_newmax"] = mx1
    for ts, pages, lost, top in wss:
        i = bin_at(ts - 0.5)
        if i is None:
            continue
        b = bins[i]
        b["ws"] = b.get("ws", 0) + pages
        b["ws_top"] = top
    mem = []
    mp = os.path.join(S, f"mem-{tag}.csv")
    if os.path.exists(mp):
        prev = None
        for d in csv.DictReader(open(mp, encoding="utf-8-sig")):
            if not d.get("hard") or not d.get("pid"):
                prev = None
                continue
            t = iso(d["utc"])
            h = int(d["hard"])
            if prev and prev[2] == d["pid"] and t > prev[0]:
                av = float(d["avail_mib"]) if d.get("avail_mib") else float("nan")
                mem.append((prev[0], t, (h - prev[1]) / (t - prev[0]), av))
            prev = (t, h, d["pid"])
    for i, b in enumerate(bins):
        start = ends[i - 1] if i else b["end"] - 1.0
        cover, hs, avs = 0.0, 0.0, 0.0
        for a1, b1, h, av in mem:
            ov = min(b1, b["end"]) - max(a1, start)
            if ov > 0:
                cover += ov
                hs += h * ov
                avs += av * ov
        if cover >= 0.6 * (b["end"] - start):
            b["hard"] = hs / cover
            b["avail"] = avs / cover
        b["w"] = None
        for w, (a, z) in win.items():
            if a < b["end"] <= z:
                b["w"] = w
        if "idle" in b and "cpuidle" in b:
            b["titleidle"] = b["idle"] - b["cpuidle"]  # the card idle while the title had not submitted (ms/s)
        if b["w"] == "spin":
            on = max([o for o in onsets if o <= b["end"]] or [win["spin"][0]])
            b["rel"] = b["end"] - on
            b["held"] = hold is None or b["rel"] <= hold + 0.5
    return {"tag": tag, "marks": m, "env": env, "bins": bins, "sites": sites, "win": win, "has_mem": bool(mem),
            "has_ws": bool(wss), "has_res": bool(cums)}


def pct(v, p):
    v = sorted(v)
    if not v:
        return 0.0
    k = (len(v) - 1) * p
    f = int(k)
    return v[f] + (v[min(f + 1, len(v) - 1)] - v[f]) * (k - f)


def thresholds(run):
    quiet = [b for b in run["bins"] if b["w"] == "spin" and b["o50"] == 0]
    th = {}
    for g, feats in GROUPS.items():
        for f, floor in feats:
            vals = [b.get(f, 0) for b in quiet]
            th[f] = max(pct(vals, 0.9), floor)
    return th, quiet


def present(b, th):
    """Groups present in a bin, with the features that made them so."""
    out = {}
    for g, feats in GROUPS.items():
        hit = [f for f, _ in feats if b.get(f, 0) > th[f] and (f not in ("hard",) or "hard" in b) and (f != "ws" or "ws" in b)]
        if hit:
            out[g] = hit
    return out


def fmt(v, p=1):
    return "-" if v is None else f"{v:.{p}f}"


def main(argv):
    S = None
    tags = None
    auto = False
    nlist = 0
    jout = None
    since = "2026-11-29T23:28"
    it = iter(argv)
    for a in it:
        if a == "--dir":
            S = next(it)
        elif a == "--tags":
            tags = [x for x in next(it).split(",") if x]
        elif a == "--auto":
            auto = True
        elif a == "--all":
            since = ""
        elif a == "--list":
            nlist = int(next(it))
        elif a == "--json":
            jout = next(it)
    if S is None:
        here = os.path.dirname(os.path.abspath(__file__))
        S = here if any(x.startswith("bench-") and x.endswith(".log") for x in os.listdir(here)) else DEFAULT_S
        if not S:
            sys.exit("turn-attr.py: no bench folder: pass --dir <folder> or set VICTORY_BENCH_DIR")
    if auto or not tags:
        tags = (tags or []) + [t for t in inventory(S, since) if t not in (tags or [])]
    runs = []
    for tag in tags:
        try:
            runs.append(read_run(S, tag))
        except (OSError, KeyError, ValueError) as e:
            print(f"# {tag}: skipped ({e})")
    pool = {"o50": {}, "o100": {}}
    quiet_rate = {}
    nq_all = 0
    tot = {"o50": 0, "o100": 0}
    none = {"o50": 0, "o100": 0}
    feat_hits = {"o50": {}, "o100": {}}
    rel_tab = {}
    means = {"o100": [], "o50only": [], "quiet": [], "stand": []}
    worst = []
    longbins = {"o50": [], "o100": []}
    quietpr = []
    paired = {}
    print("tag | env (beyond control) | spin s | focus | >50 | >100 | longest | onsets | avail MiB med | mem/ws/res lines")
    for r in runs:
        th, quiet = thresholds(r)
        spin = [b for b in r["bins"] if b["w"] == "spin"]
        game = [b for b in r["bins"] if b["w"] == "game"]
        m = r["marks"]
        foc = m.get("focus_spin", "")
        focus = (foc.count("1") / len(foc) * 100) if foc else None
        av = [b["avail"] for b in spin if "avail" in b]
        extra = ",".join(f"{k[8:]}={v}" for k, v in sorted(r["env"].items()) if k.startswith("VICTORY_") and k not in (
            "VICTORY_SLOT_EVICT", "VICTORY_HOST_TEXTURE_SWEEP", "VICTORY_DYNAMIC_SLOTS", "VICTORY_KEYS_FILE", "VICTORY_KEYS_PAD_ONLY"))
        print(f"{r['tag']} | {extra[:90]} | {len(spin)} | {fmt(focus, 0)}% | {sum(b['o50'] for b in spin)} | {sum(b['o100'] for b in spin)} | "
              f"{fmt(max((b['mx'] for b in spin), default=None), 0)} | {len(m.get('spin_onsets') or [1])} | {fmt(statistics.median(av) if av else None, 0)} | "
              f"{'m' if r['has_mem'] else '-'}{'w' if r['has_ws'] else '-'}{'r' if r['has_res'] else '-'}")
        if focus is not None and focus < 100:
            print(f"   (focus under 100 %: counted anyway; check)")
        for b in quiet:
            nq_all += 1
            pq = present(b, th)
            quietpr.append(pq)
            for g in pq:
                quiet_rate[g] = quiet_rate.get(g, 0) + 1
            means["quiet"].append(b)
        for b in game:
            if b["o50"] == 0:
                means["stand"].append(b)
        for b in spin:
            if b["o50"] == 0:
                continue
            pr = present(b, th)
            (means["o100"] if b["o100"] else means["o50only"]).append(b)
            for key in ("o50", "o100"):
                n = b[key]
                if not n:
                    continue
                tot[key] += n
                longbins[key].append((n, pr))
                if not pr:
                    none[key] += n
                for g, fs in pr.items():
                    pool[key][g] = pool[key].get(g, 0) + n
                    for f in fs:
                        feat_hits[key][f] = feat_hits[key].get(f, 0) + n
            rb = b["rel"]
            bucket = "0-1" if rb <= 1.0 else "1-2" if rb <= 2.0 else "2-3" if rb <= 3.0 else "3-6" if rb <= 6.0 else ">6 held" if b["held"] else "released"
            if not b["held"] and bucket != "released":
                bucket = "released"
            rt = rel_tab.setdefault(bucket, [0, 0, 0])
            rt[0] += b["o50"]
            rt[1] += b["o100"]
            worst.append((b["mx"], r["tag"], b, pr))
        for b in spin:
            if b["o50"] == 0:
                rb = b["rel"]
                bucket = "0-1" if rb <= 1.0 else "1-2" if rb <= 2.0 else "2-3" if rb <= 3.0 else "3-6" if rb <= 6.0 else ">6 held" if b["held"] else "released"
                if not b["held"]:
                    bucket = "released"
                rel_tab.setdefault(bucket, [0, 0, 0])[2] += 1
        PK = ["pwait", "recms", "bind", "pso", "detmb", "tex", "admit", "noroom", "hostcopy", "land", "resid", "cardwait", "sw", "sync",
              "flightwait", "prep", "refresh", "cpuidle", "titleidle", "hard", "ws", "res_ms", "res_n", "present", "presmax", "fgbefore"]
        lb = [b for b in spin if b["o100"]]
        l5 = [b for b in spin if b["o50"]]
        sq = [b for b in game if b["o50"] == 0]
        for f in PK:
            def mv(bs):
                v = [b[f] for b in bs if f in b] if f in ("hard", "ws") else [b.get(f, 0) for b in bs]
                return statistics.mean(v) if v else None
            paired.setdefault(f, []).append((r["tag"], mv(l5), mv(lb), mv(quiet), mv(sq)))
        if r["sites"]:
            agg = {}
            for ts, text in r["sites"]:
                w = "spin" if r["win"]["spin"][0] < ts <= r["win"]["spin"][1] + 10 else "game" if "game" in r["win"] and r["win"]["game"][0] < ts <= r["win"]["game"][1] + 10 else None
                if not w:
                    continue
                for it2 in SITE_ITEM.finditer(text):
                    k = (w, it2.group(1), f"{it2.group(2)}:{it2.group(3)}", it2.group(4))
                    a0 = agg.setdefault(k, [0, 0.0])
                    a0[0] += int(it2.group(5))
                    a0[1] += float(it2.group(6))
            print("   resident sites (VICTORY_RESIDENT_SITES, summed 10-s lines whose end falls in the window):")
            for k, (n, ms) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:10]:
                print(f"     {k[0]:5s} {k[1]:8s} {k[2]} on {k[3]}: {n} times {ms:.0f} ms ({ms / max(n, 1):.2f} ms each)")
    print()
    for key, label in (("o50", "frames over 50 ms"), ("o100", "frames over 100 ms")):
        T = tot[key]
        if not T:
            continue
        print(f"== {label}: {T} in spin bins; quiet spin bins {nq_all}")
        rows = []
        for g in GROUPS:
            s = pool[key].get(g, 0) / T
            q = quiet_rate.get(g, 0) / nq_all if nq_all else 0
            rows.append((s - q, g, s, q))
        for ex, g, s, q in sorted(rows, reverse=True):
            fs = sorted(((feat_hits[key].get(f, 0), f) for f, _ in GROUPS[g]), reverse=True)
            print(f"   {g:10s} long share {100 * s:5.1f}%  quiet rate {100 * q:5.1f}%  excess {100 * ex:+5.1f}  | " +
                  ", ".join(f"{f} {100 * n / T:.0f}%" for n, f in fs if n))
        print(f"   none       {100 * none[key] / T:5.1f}% of {label} in bins with no cause present")
        # Sequential cover: take the cause with the largest excess, charge it the long frames of the bins it is
        # present in, drop those bins, repeat. Each long frame is charged once.
        left = [(n, pr) for n, pr in longbins[key]]
        qleft = list(quietpr)
        order = []
        while left:
            best = None
            for g in GROUPS:
                s1 = sum(n for n, pr in left if g in pr) / T
                q1 = sum(1 for pr in qleft if g in pr) / len(quietpr) if quietpr else 0
                if s1 > 0 and (best is None or s1 - q1 > best[0]):
                    best = (s1 - q1, g, s1, q1)
            if not best or best[0] <= 0:
                break
            order.append(best)
            left = [(n, pr) for n, pr in left if best[1] not in pr]
            qleft = [pr for pr in qleft if best[1] not in pr]
        print("   sequential cover (each long frame charged once, largest excess first): " +
              ", ".join(f"{g} {100 * s1:.1f}% (quiet {100 * q1:.1f}%)" for _, g, s1, q1 in order) +
              f", left {100 * sum(n for n, _ in left) / T:.1f}%")
    print("\n== seconds since the last onset (spin bins): >50 / >100 frames / quiet bins")
    for k in ("0-1", "1-2", "2-3", "3-6", ">6 held", "released"):
        if k in rel_tab:
            a, b2, c = rel_tab[k]
            print(f"   {k:9s} >50 {a:4d}  >100 {b2:3d}  quiet bins {c}")
    print("\n== within-run, per SECOND: median over runs of (mean in long bins) / (mean in quiet spin bins); quiet spin / quiet standing")
    for f, rows in paired.items():
        r50 = [a / q for _, a, _, q, _ in rows if a is not None and q]
        r100 = [c / q for _, _, c, q, _ in rows if c is not None and q]
        rs = [q / st for _, _, _, q, st in rows if q is not None and st]
        med = lambda v: fmt(statistics.median(v) if v else None, 2)
        print(f"   {f:10s} >50 bins x{med(r50)} (runs {len(r50)})  >100 bins x{med(r100)} (runs {len(r100)})  quiet spin/standing x{med(rs)}")
    print("\n== mean per bin (per-frame stats as per second): >100 bins | >50-only bins | quiet spin | quiet standing")
    keys = ["mx", "n", "bind", "pso", "shader", "detmb", "tex", "admit", "noroom", "texback", "hostcopy", "land", "resid",
            "cardwait", "sw", "sync", "flightwait", "prep", "refresh", "cpuidle", "titleidle", "hard", "avail", "ws", "res_ms", "res_n",
            "present", "presmax", "fgbefore", "fgoff", "reset"]
    for k in keys:
        vals = []
        for g in ("o100", "o50only", "quiet", "stand"):
            bs = [b for b in means[g] if (k in b) or k in ("bind", "pso", "shader", "admit", "noroom", "texback", "hostcopy", "fgoff", "reset", "res_ms", "res_n")]
            if k in ("hard", "avail", "ws"):
                bs = [b for b in means[g] if k in b]
            v = [b.get(k, 0) for b in bs]
            vals.append(f"{statistics.mean(v):8.2f} (n {len(v):3d})" if v else "       -        ")
        print(f"   {k:10s} " + " | ".join(vals))
    if nlist:
        print(f"\n== the {nlist} worst spin bins")
        for mx, tag, b, pr in sorted(worst, key=lambda x: -x[0])[:nlist]:
            d = ", ".join(f"{g}({'/'.join(fs)})" for g, fs in pr.items()) or "none"
            iso_end = datetime.datetime.fromtimestamp(b["end"], datetime.timezone.utc).strftime("%H:%M:%S.%f")[:12]
            extras = f"bind {b.get('bind', 0)} pso {b.get('pso', 0)} det {fmt(b.get('detmb'))} tex {fmt(b.get('tex'))} land {fmt(b.get('land'))} rest {fmt(b.get('resid'))} " \
                     f"sw {fmt(b.get('sw'))} sync {fmt(b.get('sync'))} hard {fmt(b.get('hard'), 0)} ws {b.get('ws', '-')} res {fmt(b.get('res_ms'), 0)} ms/{b.get('res_n', '-')} presmax {fmt(b.get('presmax'))}"
            print(f"   {tag} {iso_end} +{b['rel']:.1f}s {'held' if b['held'] else 'free'} longest {mx:.0f} >50 {b['o50']} >100 {b['o100']} | {d} | {extras}")
            if b.get("ws_top"):
                print(f"        ws: {b['ws_top'][:300]}")
    if jout:
        json.dump([{"tag": r["tag"], "bins": r["bins"]} for r in runs], open(jout, "w"), separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1:])
