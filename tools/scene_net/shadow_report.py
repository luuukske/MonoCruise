"""What a drive's log says: ACC's own tracker against the scene network, and which was right.

usage: python tools/scene_net/shadow_report.py [scene_shadow.csv ...] [--since UTC] [--list N]
In lane: within 1.5 m of ego's later path. Next lane: 3 to 6 m off it. Both locks include the failsafe.
"ACC" is what ACC published as a lead, whoever picked it: the tracker's blinker rule applies on top.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BANDS = ((0, 15), (15, 30), (30, 999))
COLUMNS = {"tracker": "today", "network": "net", "alone": "alone", "ACC": "acc"}
SPLITS = {"all": lambda r: True, "map": lambda r: r["map"], "no map": lambda r: not r["map"],
          "TruckersMP": lambda r: r["tmp"], "blinker on": lambda r: r["blinker"]}


def read(paths, since=""):
    rows = []
    for k, p in enumerate(paths):
        with open(p, newline="", encoding="utf-8") as fh:
            for raw in csv.DictReader(fh):
                if raw["utc"] < since:
                    continue
                r = {key: (float(v) if v else None) for key, v in raw.items() if key != "utc"}
                r.update(utc=raw["utc"], key=(k, r["frame"], raw["utc"]), who=(k, r["track"]))
                r["today"] = r["acc_score"] > 0 or r["acc_failsafe"] > 0
                r["net"] = r["net_score"] > 0 or r["acc_failsafe"] > 0
                r["alone"] = r["net_score"] > 0
                r["acc"] = bool(r.get("acc_lead"))
                r["judged"] = (r["true_lat_m"] is not None and not r["unforeseen"] and not r["trailer"]
                               and r["age_s"] >= 0.5)
                rows.append(r)
    return rows


def pct(hit, total):
    return f"{100 * hit / total:5.1f}" if total else "    -"


def table(rows) -> None:
    def line(name, hits, total):
        print(f"{name:34}" + "".join(f"{pct(hits[k], total):>9}" for k in COLUMNS.values()) + f"{total:>9}")

    def locked(name, group):
        line(name, {k: sum(r[k] for r in group) for k in COLUMNS.values()}, len(group))

    judged = [r for r in rows if r["judged"]]
    print("\n" + " " * 34 + "".join(f"{c:>9}" for c in (*COLUMNS, "samples")))
    for lo, hi in BANDS:
        band = [r for r in judged if lo <= r["true_bend_deg"] < hi and not r["stopped"]]
        for what, keep in (("in lane, locked", lambda a: a <= 1.5), ("next lane, locked", lambda a: 3.0 <= a <= 6.0)):
            locked(f"{what}, bend {lo}+", [r for r in band if keep(abs(r["true_lat_m"]))])
    for what, keep in (("stopped in lane, locked", lambda a: a <= 1.5),
                       ("stopped next lane, locked", lambda a: 3.0 <= a <= 6.0)):
        locked(what, [r for r in judged if r["stopped"] and keep(abs(r["true_lat_m"]))])
    frames = defaultdict(list)
    for r in rows:
        frames[r["key"]].append(r)
    count = {k: [0, 0] for k in COLUMNS.values()}
    with_lead = 0
    for group in frames.values():
        good = [r for r in group if r["judged"]]
        truth = min((r["true_along_m"] for r in good if abs(r["true_lat_m"]) <= 1.5 and not r["stopped"]), default=np.inf)
        with_lead += truth < 100.0
        for name, c in count.items():
            lead = min((r for r in good if r[name]), key=lambda r: r["true_along_m"], default=None)
            at = lead["true_along_m"] if lead else np.inf
            c[0] += lead is not None and abs(lead["true_lat_m"]) >= 2.5 and truth > at
            c[1] += truth < 100.0 and at > truth + 1.0
    line("frames with a phantom lead", {k: c[0] for k, c in count.items()}, len(frames))
    line("frames with a missed lead", {k: c[1] for k, c in count.items()}, with_lead)


def episodes(rows, min_s=0.5):
    """Stretches where only one of the two held a vehicle, longest first."""
    tracks = defaultdict(list)
    for r in rows:
        if not r["trailer"]:
            tracks[r["who"]].append(r)
    out = []
    for group in tracks.values():
        run = []
        for r in [*group, None]:
            apart = r is not None and r["today"] != r["net"]
            if run and (not apart or r["net"] != run[0]["net"] or r["t_s"] - run[-1]["t_s"] > 1.0):
                if run[-1]["t_s"] - run[0]["t_s"] >= min_s:
                    out.append(run)
                run = []
            if apart:
                run.append(r)
    return sorted(out, key=lambda e: e[0]["t_s"] - e[-1]["t_s"])


def list_episodes(eps, limit) -> None:
    right = defaultdict(int)
    lines = []
    for e in eps:
        lats = [abs(r["true_lat_m"]) for r in e if r["judged"]]
        lat = float(np.median(lats)) if lats else None
        truth = "unknown" if lat is None else "in lane" if lat <= 1.5 else "not in lane" if lat >= 2.5 else "between"
        holder = "network" if e[0]["net"] else "tracker"
        who = "" if truth in ("unknown", "between") else (
            holder if (truth == "in lane") else ("tracker" if holder == "network" else "network"))
        right[who or "undecided"] += 1
        first = e[0]
        lines.append(f"{first['utc'][:19]}  {e[-1]['t_s'] - first['t_s']:4.1f} s  only {holder:8} at {first['dist_m']:4.0f} m, "
                     f"{first['speed_ms'] * 3.6:4.0f} km/h, bend {first['bend_deg']:3.0f}, "
                     f"blinker {'LR'[first['blinker'] > 0] if first['blinker'] else '-'}: {truth:12} right: {who or '?'}")
    print(f"\nDisagreements of 0.5 s or more: {len(eps)}. Right: " + ", ".join(f"{k} {v}" for k, v in sorted(right.items())))
    print("\n".join(lines[:limit]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="*", type=Path, default=[ROOT / "scene_shadow.csv"])
    ap.add_argument("--since", default="", help="only rows from this UTC time on, e.g. 2026-12-29T18:00")
    ap.add_argument("--list", type=int, default=25, dest="limit")
    a = ap.parse_args()
    rows = read(a.logs, a.since)
    if not rows:
        print("no rows")
        return
    answer = [r["answer_ms"] for r in rows]
    print(f"{len(rows)} rows, {len({r['key'] for r in rows})} frames, {rows[0]['utc'][:19]} to {rows[-1]['utc'][:19]} UTC, "
          f"answer {np.median(answer):.1f} ms, p95 {np.quantile(answer, 0.95):.1f} ms")
    for name, keep in SPLITS.items():
        part = [r for r in rows if keep(r)]
        if part and (name == "all" or len(part) < len(rows)):
            print(f"\n{name}", end="")
            table(part)
    list_episodes(episodes(rows), a.limit)


if __name__ == "__main__":
    main()
