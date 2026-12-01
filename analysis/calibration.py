"""Predicted vs observed departures for starting-yard boxes (TRAIN check sets).

At the first event of a check set, the belief model predicts for every
starting-yard box P(leaves before the data ends) and how (ship / truck).
This compares that with what happened, by segment.

Usage: python3 -m analysis.calibration --set warm_g
"""

import argparse
import json
import os
from collections import defaultdict

from src.event_reader import read_events
from solution.belief import parse_ts
from solution.my_strategy import MyStrategy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="warm_g")
    a = ap.parse_args()
    d = os.path.join(ROOT, "analysis", "out", "sets", a.set)
    with open(os.path.join(d, "initial_state.json")) as f:
        init = json.load(f)
    with open(os.path.join(d, "params.json")) as f:
        params = json.load(f)
    with open(os.path.join(ROOT, "data", "yard_layout.json")) as f:
        layout = json.load(f)
    events = read_events(os.path.join(d, "events.jsonl"))
    t0, t1 = parse_ts(events[0].timestamp), parse_ts(events[-1].timestamp)
    strat = MyStrategy(config={"horizon_h": t1 - t0}, params=params)
    strat.initialize(layout, init)
    strat.on_event(events[0])
    b = strat.belief
    out = {}
    for e in events:
        if e.type in ("LOAD", "TRUCK_DLVR") and e.container_id not in out:
            out[e.container_id] = e.type
    seg = defaultdict(lambda: [0, 0.0, 0, 0.0, 0, 0])
    for cid, box in b.boxes.items():
        _, loads = b.profile(box)
        p_leave = b.leave_prob(box)
        # split predicted leave into ship / truck by a walk with loads only
        p_ship = 0.0
        S = 1.0
        for t, _, m, _ in loads:
            p_ship += S * m
            S *= 1 - m
        n_vis = len(loads)
        to = box.vessel in b.truck_only
        key = ("truck-only" if to else f"{min(n_vis, 2)} visits in window",
               "overdue" if box.stage else "on time")
        r = seg[key]
        r[0] += 1
        r[1] += p_leave
        r[2] += cid in out
        r[3] += min(p_ship, p_leave)
        r[4] += out.get(cid) == "LOAD"
        r[5] += out.get(cid) == "TRUCK_DLVR"
    print(f"{a.set}: {t1 - t0:.0f} h of data, {len(b.boxes)} starting-yard boxes")
    print(f"{'segment':34s} {'n':>5s} {'P(leave) pred':>13s} {'obs':>6s}"
          f" {'ship pred*':>10s} {'obs':>6s} {'truck obs':>9s}")
    for k in sorted(seg):
        n, pl, ol, ps, os_, ot = seg[k]
        print(f"{' / '.join(k):34s} {n:5d} {pl / n:13.3f} {ol / n:6.3f}"
              f" {ps / n:10.3f} {os_ / n:6.3f} {ot / n:9.3f}")
    print("* ship pred ignores truck competition (upper bound)")


if __name__ == "__main__":
    main()
