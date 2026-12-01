"""Train-derived check sets and a parallel evaluator (TRAIN ONLY).

Check sets (built under analysis/out/sets/<name>/):
  oos       fit on days 1-10; run all of train; score only retrievals in days 11-20
  warm_g    Greedy fills the yard for days 1-10; the yard is exported the way
            test's start looks (ghosts dropped, tiers re-packed); days 11-20
            are replayed from it with day-10 parameters
  warm_r    the same with a (seeded) Random fill
  warm_g7   Greedy warm start at day 7, day-7 parameters
  warm_g13  Greedy warm start at day 13, day-13 parameters

Usage:
  python3 -m analysis.evalkit build
  python3 -m analysis.evalkit run --name base --seeds 1 2 [--set key=value ...]
Results are appended to analysis/out/evals.jsonl.
"""

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from datetime import datetime, timezone

from src.baseline_greedy import GreedyStrategy
from src.baseline_random import RandomStrategy
from src.event_reader import read_events
from src.simulator import Simulator
from src.yard_state import YardState
from solution.belief import parse_ts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "data", "train")
OUT = os.path.join(ROOT, "analysis", "out")
SETS = os.path.join(OUT, "sets")
ALL_SETS = ["oos", "warm_g", "warm_r", "warm_g7", "warm_g13"]


def _layout():
    with open(os.path.join(ROOT, "data", "yard_layout.json")) as f:
        return json.load(f)


def _raw_events():
    with open(os.path.join(TRAIN, "events.jsonl")) as f:
        return [line for line in f if line.strip()]


def _cut(day):
    """Hours at the start of train day `day` + 1 (day 1 = Jan 1)."""
    return parse_ts("2025-01-01T00:00:00") + 24.0 * day


def _write(name, init, lines, params, meta):
    d = os.path.join(SETS, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "initial_state.json"), "w") as f:
        json.dump(init, f)
    with open(os.path.join(d, "events.jsonl"), "w") as f:
        f.writelines(lines)
    with open(os.path.join(d, "params.json"), "w") as f:
        json.dump(params, f, indent=1)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def _fit(day):
    from analysis.fit_params import fit
    return fit(TRAIN, os.path.join(ROOT, "data", "vessel_schedule.json"),
               until_day=day, verbose=False, keep_mixed=True)  # unused by solution/


def _warm(name, day, filler):
    layout = _layout()
    with open(os.path.join(TRAIN, "initial_state.json")) as f:
        init = json.load(f)
    lines = _raw_events()
    cut = _cut(day)
    head, tail = [], []
    for line in lines:
        (head if parse_ts(json.loads(line)["timestamp"]) < cut else tail).append(line)
    yard = YardState(layout)
    yard.load_initial_state(init)
    if filler == "random":
        random.seed(0)
        strat = RandomStrategy()
    else:
        strat = GreedyStrategy()
    strat.initialize(layout, init)
    events = [e for e in read_events(os.path.join(TRAIN, "events.jsonl"))
              if parse_ts(e.timestamp) < cut]
    Simulator(yard, strat).run(events)
    # ghosts: arrived after their retrieval was recorded -> drop, as at test start
    retrieved, ghosts = set(), set()
    for e in events:
        if e.type in ("LOAD", "TRUCK_DLVR"):
            retrieved.add(e.container_id)
        elif e.container_id in retrieved:
            ghosts.add(e.container_id)
    state = yard.export_state()
    stacks = {}
    for c in state["containers"]:
        if c["container_id"] in ghosts:
            continue
        p = c["position"]
        stacks.setdefault((p["block"], p["bay"], p["row"]), []).append(c)
    out = []
    for key, cs in stacks.items():
        for t, c in enumerate(sorted(cs, key=lambda c: c["position"]["tier"]), 1):
            c["position"]["tier"] = t
            out.append(c)
    # overdue share (named visit already over) for the record
    meta = {"kind": "warm", "day": day, "filler": filler,
            "initial": len(out), "ghosts_dropped": len(ghosts),
            "events": len(tail), "score_from": None}
    _write(name, {"containers": out}, tail, _fit(day), meta)
    return name, meta


def _oos():
    with open(os.path.join(TRAIN, "initial_state.json")) as f:
        init = json.load(f)
    meta = {"kind": "oos", "day": 10, "score_from": _cut(10)}
    _write("oos", init, _raw_events(), _fit(10), meta)
    return "oos", meta


def build():
    os.makedirs(SETS, exist_ok=True)
    jobs = [("warm_g", 10, "greedy"), ("warm_r", 10, "random"),
            ("warm_g7", 7, "greedy"), ("warm_g13", 13, "greedy")]
    with mp.Pool(5) as pool:
        res = [pool.apply_async(_warm, j) for j in jobs]
        res.append(pool.apply_async(_oos))
        for r in res:
            name, meta = r.get()
            print(name, meta)


class _Scored(Simulator):
    """Counts reshuffles only for retrievals at or after score_from."""

    def __init__(self, *a, score_from=None, **k):
        super().__init__(*a, **k)
        self.score_from = score_from
        self.n = self.r = 0
        self._t = None

    def _handle_retrieval(self, event):
        before = self.stats.total_reshuffles
        super()._handle_retrieval(event)
        if self.score_from is None or parse_ts(event.timestamp) >= self.score_from:
            self.n += 1
            self.r += self.stats.total_reshuffles - before


def run_one(args):
    name, cfg, seed = args
    from solution.my_strategy import MyStrategy
    d = os.path.join(SETS, name)
    with open(os.path.join(d, "initial_state.json")) as f:
        init = json.load(f)
    with open(os.path.join(d, "params.json")) as f:
        params = json.load(f)
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    layout = _layout()
    events = read_events(os.path.join(d, "events.jsonl"))
    yard = YardState(layout)
    yard.load_initial_state(init)
    c = dict(cfg)
    if seed is not None:
        c["jitter_seed"] = seed
    strat = MyStrategy(config=c, params=params)
    strat.initialize(layout, init)
    sim = _Scored(yard, strat, score_from=meta.get("score_from"))
    t = time.time()
    stats = sim.run(events)
    return {"set": name, "seed": seed, "rpr": sim.r / max(sim.n, 1),
            "reshuffles": sim.r, "retrievals": sim.n,
            "violations": stats.hard_constraint_violations,
            "fallbacks": strat.stats["fallbacks"], "sec": round(time.time() - t, 1)}


def evaluate(name, cfg, sets=None, seeds=(1, 2), procs=10, log=True):
    sets = sets or ALL_SETS
    jobs = [(s, cfg, seed) for s in sets for seed in seeds]
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(procs, len(jobs))) as pool:
        rows = pool.map(run_one, jobs)
    by = {}
    for r in rows:
        by.setdefault(r["set"], []).append(r["rpr"])
    per = {s: sum(v) / len(v) for s, v in by.items()}
    mean = sum(per.values()) / len(per)
    rec = {"name": name, "cfg": cfg, "seeds": list(seeds), "mean": round(mean, 5),
           "per_set": {s: round(v, 5) for s, v in per.items()},
           "fallbacks": sum(r["fallbacks"] for r in rows),
           "violations": sum(r["violations"] for r in rows),
           "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if log:
        with open(os.path.join(OUT, "evals.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec, rows


def _val(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--sets", nargs="*", default=None)
    r.add_argument("--seeds", nargs="*", type=int, default=[1, 2])
    r.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "build":
        build()
        return
    cfg = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = _val(v)
    rec, _ = evaluate(a.name, cfg, a.sets, a.seeds)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
