"""One simulator run that also prints the strategy's internal counters.

Usage: python3 -m analysis.run_check [--data-dir data/train] [--set key=value ...]
Refuses the test set: test is only for the final run via src.run.
"""

import argparse
import json
import os

from src.event_reader import read_events
from src.simulator import Simulator
from src.yard_state import YardState
from solution.my_strategy import MyStrategy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_val(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def run(data_dir, config=None, params=None, quiet=True):
    with open(os.path.join(ROOT, "data", "yard_layout.json")) as f:
        layout = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        init = json.load(f)
    events = read_events(os.path.join(data_dir, "events.jsonl"))
    yard = YardState(layout)
    yard.load_initial_state(init)
    strat = MyStrategy(config=config, params=params)
    strat.initialize(layout, init)
    stats = Simulator(yard, strat).run(events)
    return stats, strat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    if "test" in os.path.abspath(a.data_dir).split(os.sep):
        raise SystemExit("use src.run for the single final test run")
    cfg = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = parse_val(v)
    stats, strat = run(a.data_dir, cfg)
    s = stats.summary()
    print(json.dumps({"config": cfg, "rpr": s["reshuffles_per_retrieval"],
                      "reshuffles": s["total_reshuffles"],
                      "violations": s["hard_constraint_violations"],
                      "errors": s["errors"], "sec": s["elapsed_sec"],
                      "internal": strat.stats,
                      "truck_mult": round(strat.belief.truck_mult, 3)}))


if __name__ == "__main__":
    main()
