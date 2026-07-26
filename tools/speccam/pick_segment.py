#!/usr/bin/env python3
"""Rank 60s windows of a recording by visual activity (mean luma frame diff).

Usage: pick_segment.py <ydif.txt> [window_s]
ydif.txt comes from:
  ffmpeg -i in.webm -vf "signalstats,metadata=print:key=lavfi.signalstats.YDIF:file=ydif.txt" -f null -
Prints the top windows as: start_s  score
"""
import re
import sys

path = sys.argv[1]
win = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0

# pairs of lines: "frame:N pts:P pts_time:T" then "lavfi.signalstats.YDIF=V"
times, vals = [], []
t = None
for line in open(path):
    m = re.search(r"pts_time:([0-9.]+)", line)
    if m:
        t = float(m.group(1))
        continue
    m = re.search(r"YDIF=([0-9.]+)", line)
    if m and t is not None:
        times.append(t)
        vals.append(float(m.group(1)))
        t = None

if not times:
    sys.exit("no data parsed")

dur = times[-1]
# per-second activity
per_sec = {}
for tt, v in zip(times, vals):
    per_sec.setdefault(int(tt), []).append(v)
sec_score = {s: sum(v) / len(v) for s, v in per_sec.items()}

scores = []
for start in range(0, int(dur - win) + 1, 5):
    s = sum(sec_score.get(x, 0) for x in range(start, start + int(win)))
    scores.append((s, start))
scores.sort(reverse=True)

print(f"duration {dur:.0f}s, window {win:.0f}s — top windows:")
seen = []
for s, start in scores:
    if any(abs(start - x) < win / 2 for x in seen):
        continue
    seen.append(start)
    print(f"  start={start:4d}s  score={s:8.1f}")
    if len(seen) >= 5:
        break
