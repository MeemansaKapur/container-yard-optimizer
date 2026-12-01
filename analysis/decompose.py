"""Classify every reshuffle of a TRAIN run by cause (error analysis).

For each retrieval, every box above the target is one reshuffle (a blocker).
  * start-on-start : blocker and target both from the starting yard, blocker
                     never moved -> fixed before the first decision
  * relocated      : blocker had been moved by an earlier dig-out
  * our placement  : blocker sits where MyStrategy put it
Also reports how often dug-out boxes land back on their own stack, and how
many of our direct blockers never leave the yard.

Usage: python3 -m analysis.decompose [--data-dir data/train | --set warm_g]
The simulator is subclassed only to observe; src/ is not modified.
"""

import argparse
import json
import os
from collections import Counter

from src.event_reader import read_events
from src.simulator import Simulator
from src.yard_state import YardState
from solution.my_strategy import MyStrategy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Observed(Simulator):

    def __init__(self, *a, initial=(), **k):
        super().__init__(*a, **k)
        self.initial = set(initial)
        self.moved = set()
        self.causes = Counter()
        self.our_blockers = []
        self.back_same = self.relocs = 0

    def _do_retrieval(self, target_id, above):
        if above:
            pos = self.yard.get_container_position(target_id)
            stack = (pos.block, pos.bay, pos.row)
            for c in above:
                if c in self.moved:
                    self.causes["relocated"] += 1
                elif c in self.initial and target_id in self.initial:
                    self.causes["start-on-start"] += 1
                elif c in self.initial:
                    self.causes["start-on-placed"] += 1
                else:
                    self.causes["our placement"] += 1
                    self.our_blockers.append(c)
        super()._do_retrieval(target_id, above)
        for c in above:
            self.moved.add(c)
            p = self.yard.get_container_position(c)
            if p is not None:
                self.relocs += 1
                self.back_same += (p.block, p.bay, p.row) == stack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--set", default=None, help="check set from analysis.evalkit")
    ap.add_argument("--cfg", default="{}", help="JSON config overrides")
    a = ap.parse_args()
    params = None
    if a.set:
        a.data_dir = os.path.join(ROOT, "analysis", "out", "sets", a.set)
        with open(os.path.join(a.data_dir, "params.json")) as f:
            params = json.load(f)
    if "test" in os.path.abspath(a.data_dir).split(os.sep):
        raise SystemExit("error analysis runs on train only")
    with open(os.path.join(ROOT, "data", "yard_layout.json")) as f:
        layout = json.load(f)
    with open(os.path.join(a.data_dir, "initial_state.json")) as f:
        init = json.load(f)
    events = read_events(os.path.join(a.data_dir, "events.jsonl"))
    yard = YardState(layout)
    yard.load_initial_state(init)
    strat = MyStrategy(config=json.loads(a.cfg), params=params)
    strat.initialize(layout, init)
    sim = Observed(yard, strat,
                   initial=[c["container_id"] for c in init["containers"]])
    stats = sim.run(events)
    retrieved = {e.container_id for e in events
                 if e.type in ("LOAD", "TRUCK_DLVR")
                 and yard.get_container_position(e.container_id) is None}
    tot = sum(sim.causes.values())
    print(f"reshuffles {stats.total_reshuffles}, "
          f"per retrieval {stats.reshuffles_per_retrieval:.4f}")
    for k, v in sim.causes.most_common():
        print(f"  {k:16s} {v:5d}  {v / tot:.1%}")
    ob = sim.our_blockers
    never = sum(1 for c in ob if c not in retrieved)
    print(f"our direct blockers that never leave in the data: "
          f"{never}/{len(ob)} ({never / max(len(ob), 1):.1%})")
    gh = sum(1 for c in ob if c in strat.ghost_ids)
    print(f"  of which ghosts (known permanent at arrival): {gh}")
    print(f"dug-out boxes put back on their own stack: "
          f"{sim.back_same}/{sim.relocs} ({sim.back_same / max(sim.relocs, 1):.1%})")


if __name__ == "__main__":
    main()
