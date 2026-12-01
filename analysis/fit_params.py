"""Fit the belief-model parameters on TRAIN only -> solution/params.json.

  * remaining-visits load-rate table c(rem) and Beta concentration kappa(rem)
  * piecewise-constant truck hazards (placed / starting-yard / truck-only)
  * prints the data checks quoted in docs/design.md
  * prints (and with --keep-mixed stores) truck hazards for a mid-run yard:
    boxes in the yard at cut days, clock from the cut (tested and rejected
    as a starting-yard table; see docs/design.md section 4)

Usage:  python3 -m analysis.fit_params [--until-day N] [--out PATH]
"""

import argparse
import json
import os
from collections import Counter, defaultdict

from solution.belief import (Schedule, parse_ts, load_group, port_rank,
                             WEIGHT_RANK, TRUCK_ONLY_DEFAULT)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BREAKS = [0, 12, 24, 48, 96, 168, 336]
MIX_CUTS = [3, 5, 7, 10, 13]   # train days at which the yard is "frozen"


def load(data_dir):
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        init = json.load(f)["containers"]
    events = []
    with open(os.path.join(data_dir, "events.jsonl")) as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    return init, events


def piece(age):
    for j in range(1, len(BREAKS)):
        if age < BREAKS[j]:
            return j - 1
    return len(BREAKS) - 1


def add_exposure(expo, a0, a1):
    """Add time in yard between ages a0 and a1 to the piece table."""
    for j in range(len(BREAKS)):
        lo = BREAKS[j]
        hi = BREAKS[j + 1] if j + 1 < len(BREAKS) else float("inf")
        ov = min(a1, hi) - max(a0, lo)
        if ov > 0:
            expo[j] += ov


def fit(data_dir, sched_path, until_day=None, verbose=True, keep_mixed=False):
    with open(sched_path) as f:
        sched = Schedule(json.load(f))
    init, events = load(data_dir)
    t0 = parse_ts(events[0]["timestamp"])
    t_end = parse_ts(events[-1]["timestamp"])
    if until_day is not None:
        t_end = t0 - (t0 % 24.0) + 24.0 * until_day
        events = [e for e in events if parse_ts(e["timestamp"]) <= t_end]

    # ---- per-container records
    rec = {}
    for c in init:
        rec[c["container_id"]] = dict(vessel=c["vessel_id"], arr=None,
                                      initial=True, out=None, tout=None,
                                      dep=c["departure_time"])
    ghosts = 0
    seen_ret = set()
    for e in events:
        cid, t = e["container_id"], parse_ts(e["timestamp"])
        if e["type"] in ("DISCHARGE", "TRUCK_RECV"):
            if cid in seen_ret:
                ghosts += 1
                rec[cid] = dict(vessel=e["vessel_id"], arr=t, initial=False,
                                out="ghost", tout=None, dep=e["departure_time"])
                continue
            rec[cid] = dict(vessel=e["vessel_id"], arr=t, initial=False,
                            out=None, tout=None, dep=e["departure_time"],
                            port=e["port_of_discharge"], w=e["weight_class"])
        else:
            r = rec.get(cid)
            if r is None or r["out"] is not None:
                seen_ret.add(cid)
                continue
            r["out"] = e["type"]
            r["tout"] = t
    placed = [r for r in rec.values() if not r["initial"]]

    # ---- visit observations (censored at the end of the fit window)
    obs = defaultdict(lambda: [0, 0])          # (vessel, i) -> [loaded, n]
    for r in rec.values():
        if r["out"] == "ghost":
            continue
        vis = sched.visits.get(r["vessel"], ())
        start = r["arr"] if r["arr"] is not None else t0
        for i, (ls, le, _) in enumerate(vis):
            if le <= t0 or le > t_end or start >= ls:
                continue
            if r["out"] == "TRUCK_DLVR" and r["tout"] < ls:
                break
            loaded = r["out"] == "LOAD" and ls - 1e-6 <= r["tout"] <= le + 1e-6
            obs[(r["vessel"], i)][1] += 1
            if loaded:
                obs[(r["vessel"], i)][0] += 1
                break
            if r["out"] is not None and r["tout"] < le:
                break

    by_rem = defaultdict(list)
    for (v, i), (k, n) in obs.items():
        by_rem[sched.rem(v, i)].append((k, n))

    def kappa(lst, c):
        N = sum(n for _, n in lst)
        if N == 0 or len(lst) < 2:
            return None
        var = sum(n * (k / n - c) ** 2 for k, n in lst) / N
        noise = sum(c * (1 - c) for k, n in lst) / N
        between = var - noise
        if between <= 1e-6:
            return 100.0
        return max(1.0, c * (1 - c) / between - 1.0)

    c_rem, k_rem, table = {}, {}, {}
    allk = sum(k for l in by_rem.values() for k, _ in l)
    alln = sum(n for l in by_rem.values() for _, n in l)
    pooled = allk / max(alln, 1)
    for rem in range(4):
        lst = by_rem.get(rem, [])
        k = sum(a for a, _ in lst)
        n = sum(b for _, b in lst)
        table[rem] = (k, n)
        c_rem[rem] = k / n if n >= 100 else None
    # fill missing levels with the 1/(rem+1) shape anchored on what exists
    anchor = [(r, c) for r, c in c_rem.items() if c is not None and r > 0]
    for rem in range(4):
        if c_rem[rem] is None:
            if rem == 0:
                c_rem[rem] = min(0.9, 1.4 * (c_rem.get(1) or pooled))
            elif anchor:
                r0, c0 = anchor[0]
                c_rem[rem] = c0 * (r0 + 1) / (rem + 1)
            else:
                c_rem[rem] = pooled
    all_lst = [x for l in by_rem.values() for x in l]
    # overall kappa: spread around each visit's own c(rem)
    N = sum(n for _, n in all_lst)
    var = sum(n * (k / n - c_rem[sched.rem(v, i)]) ** 2
              for (v, i), (k, n) in obs.items()) / max(N, 1)
    noise = sum(c_rem[sched.rem(v, i)] * (1 - c_rem[sched.rem(v, i)])
                for (v, i), (k, n) in obs.items()) / max(N, 1)
    cbar = sum(c_rem[sched.rem(v, i)] * n for (v, i), (k, n) in obs.items()) / max(N, 1)
    k_all = cbar * (1 - cbar) / max(var - noise, 1e-6) - 1.0
    k_all = max(1.0, min(k_all, 100.0))
    # Per-level kappa rests on only a handful of visits each (rem=3 gives an
    # overconfident ~235), so every level uses the pooled spread around c(rem).
    for rem in range(4):
        k_rem[rem] = k_all

    # ---- truck hazards
    truck_only = set(TRUCK_ONLY_DEFAULT)
    tabs = {name: ([0] * len(BREAKS), [0.0] * len(BREAKS))
            for name in ("placed", "placed_truckonly", "initial",
                         "initial_truckonly")}
    for r in rec.values():
        if r["out"] == "ghost":
            continue
        to = r["vessel"] in truck_only
        if r["initial"]:
            name = "initial_truckonly" if to else "initial"
            start = t0
        else:
            name = "placed_truckonly" if to else "placed"
            start = r["arr"]
        ev, ex = tabs[name]
        stop = r["tout"] if r["out"] is not None else t_end
        add_exposure(ex, 0.0, max(stop - start, 0.0))
        if r["out"] == "TRUCK_DLVR":
            ev[piece(r["tout"] - start)] += 1
    truck = {"breaks": BREAKS}
    for name, (ev, ex) in tabs.items():
        if sum(ex) < 2000.0:        # too little data (e.g. no placed truck-only)
            truck[name] = None
            continue
        # small pooling: empty late pieces borrow from the previous one
        rates = []
        for j in range(len(BREAKS)):
            if ex[j] >= 200.0:
                rates.append(ev[j] / ex[j])
            else:
                rates.append(rates[-1] if rates else 0.0)
        truck[name] = rates
    if truck["initial_truckonly"] is None:
        truck["initial_truckonly"] = truck["initial"]

    # "mixed" tables: boxes of every age in the yard at a cut day, clock from
    # the cut. This is what a strategy faces at a mid-run start (as at test
    # start): unknown-history boxes, many of them recent arrivals.
    cuts = [d for d in MIX_CUTS if t0 - (t0 % 24.0) + 24.0 * d <= t_end - 48.0]
    mix = {n: ([0] * len(BREAKS), [0.0] * len(BREAKS))
           for n in ("mixed", "mixed_truckonly")}
    for d in cuts:
        tc = t0 - (t0 % 24.0) + 24.0 * d
        for r in rec.values():
            if r["out"] == "ghost":
                continue
            arr = r["arr"] if r["arr"] is not None else t0
            stop = r["tout"] if r["out"] is not None else t_end
            if arr >= tc or stop <= tc:
                continue            # not in the yard at the cut
            ev, ex = mix["mixed_truckonly" if r["vessel"] in truck_only
                         else "mixed"]
            add_exposure(ex, 0.0, stop - tc)
            if r["out"] == "TRUCK_DLVR":
                ev[piece(r["tout"] - tc)] += 1
    for name, (ev, ex) in mix.items():
        if sum(ex) < 2000.0:
            truck[name] = None
            continue
        rates = []
        for j in range(len(BREAKS)):
            rates.append(ev[j] / ex[j] if ex[j] >= 200.0
                         else (rates[-1] if rates else 0.0))
        truck[name] = rates
    truck["mixed_cuts"] = cuts
    mixed_tables = {k: truck.pop(k) for k in ("mixed", "mixed_truckonly",
                                               "mixed_cuts")}

    params = {
        "fit": {"data_dir": os.path.relpath(data_dir, ROOT),
                "until_day": until_day},
        "rem": {"c": {str(k): round(v, 5) for k, v in c_rem.items()},
                "kappa": {str(k): round(v, 3) for k, v in k_rem.items()},
                "kappa_all": round(k_all, 3)},
        "truck": dict(truck, **mixed_tables) if keep_mixed else truck,
        "truck_only": sorted(truck_only),
    }

    if verbose:
        print(f"fit window: {events[0]['timestamp']} .. {events[-1]['timestamp']}"
              f"  ({len(events)} events)")
        print("load rate by visits still to come:")
        for rem in range(3, -1, -1):
            k, n = table[rem]
            kk = kappa(by_rem.get(rem, []), c_rem[rem])
            print(f"  rem={rem}: {k}/{n} = {k / max(n, 1):.3f}"
                  f"   (own-level kappa {kk:.1f}, not used)")
        print(f"  overall kappa around c(rem): {k_all:.1f}")
        # naive pooled kappa (no rem split) for comparison
        kk = kappa(all_lst, pooled)
        print(f"  pooled rate {pooled:.3f}, kappa without rem split: {kk:.1f}")
        for name in ("placed", "initial", "initial_truckonly", "placed_truckonly",
                     "mixed", "mixed_truckonly"):
            r = truck.get(name, mixed_tables.get(name))
            if r:
                print(f"  truck {name:18s} per 1000h: "
                      + " ".join(f"{1000 * x:.2f}" for x in r))
            else:
                print(f"  truck {name:18s}: no data -> placed table")
        _checks(sched, rec, events, placed, ghosts)
    return params


def _checks(sched, rec, events, placed, ghosts):
    """Data facts quoted in the design document."""
    # named visit = first upcoming visit?
    first = named_ok = 0
    left_on_named = 0
    for r in placed:
        if r["out"] == "ghost":
            continue
        i = sched.named_visit(r["vessel"], r["dep"])
        if i is None:
            continue
        named_ok += 1
        if i == sched.first_open(r["vessel"], r["arr"]):
            first += 1
        if r["out"] == "LOAD" and sched.visit_at(r["vessel"], r["tout"]) == i:
            left_on_named += 1
    print(f"departure_time = first upcoming visit: {first}/{named_ok}; "
          f"left on the named visit: {left_on_named / max(named_ok, 1):.1%}")
    fate = Counter(r["out"] for r in placed if r["out"] != "ghost")
    n = sum(fate.values())
    print("placed fates: " + ", ".join(f"{k or 'stays'} {v / n:.1%}"
                                         for k, v in fate.items()))
    # does anything known at arrival (besides vessel/visit) split the fate?
    src = {}
    for e in events:
        if e["type"] in ("DISCHARGE", "TRUCK_RECV"):
            src.setdefault(e["container_id"], e["type"])
    feats = {
        "source": lambda c, r: src.get(c),
        "weight": lambda c, r: r.get("w"),
        "port": lambda c, r: r.get("port"),
        "id last digit": lambda c, r: c[-1],
    }
    live = [(c, r) for c, r in rec.items()
            if not r["initial"] and r["out"] != "ghost"]
    for name, f in feats.items():
        cells = defaultdict(Counter)
        for c, r in live:
            cells[f(c, r)][r["out"]] += 1
        rows = [(k, v) for k, v in cells.items() if sum(v.values()) >= 200]
        def share(v, o):
            return v[o] / sum(v.values())
        spans = []
        for o, lab in (("LOAD", "ship"), ("TRUCK_DLVR", "truck"), (None, "stays")):
            vals = [share(v, o) for _, v in rows]
            spans.append(f"{lab} {min(vals):.0%}-{max(vals):.0%}")
        print(f"  fate by {name:13s} ({len(rows)} levels with n>=200): "
              + ", ".join(spans))
    # loading order inside windows
    info = {}
    for e in events:
        if e["type"] in ("DISCHARGE", "TRUCK_RECV"):
            info[e["container_id"]] = (e["port_of_discharge"], e["weight_class"])
    from solution.belief import parse_ts as pt
    windows = defaultdict(list)
    for e in events:
        if e["type"] != "LOAD":
            continue
        cid = e["container_id"]
        if cid not in info:
            continue
        i = sched.visit_at(e["vessel_id"], pt(e["timestamp"]))
        windows[(e["vessel_id"], i)].append(info[cid])
    port_ok = 0
    wviol = 0
    nload = 0
    for key, seq in windows.items():
        ports = [port_rank(p) for p, _ in seq]
        if ports == sorted(ports):
            port_ok += 1
        for a, b in zip(seq, seq[1:]):
            nload += 1
            if a[0] == b[0] and WEIGHT_RANK[a[1]] > WEIGHT_RANK[b[1]]:
                wviol += 1
    print(f"load windows with ports alphabetical: {port_ok}/{len(windows)}; "
          f"weight-order violations: {wviol} in {nload} consecutive loads")
    print(f"ghost placements (retrieval seen before arrival): {ghosts} "
          f"of {len(placed)} ({ghosts / max(len(placed), 1):.1%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--schedule", default=os.path.join(ROOT, "data",
                                                       "vessel_schedule.json"))
    ap.add_argument("--until-day", type=int, default=None)
    ap.add_argument("--keep-mixed", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "solution",
                                                  "params.json"))
    a = ap.parse_args()
    if "test" in os.path.abspath(a.data_dir).split(os.sep):
        raise SystemExit("refusing to fit on the test set")
    params = fit(a.data_dir, a.schedule, a.until_day, keep_mixed=a.keep_mixed)
    with open(a.out, "w") as f:
        json.dump(params, f, indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
