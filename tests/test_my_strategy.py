"""Unit tests for solution/ (standard library unittest; pytest also works).

Run:  python3 -m unittest tests.test_my_strategy -v
"""

import json
import os
import random
import unittest

from src.event_reader import read_events
from src.models import Event, Position
from src.simulator import Simulator
from src.yard_state import YardState
from solution.belief import Belief, Box, Schedule, load_group, parse_ts
from solution.my_strategy import DEFAULT_CONFIG, MyStrategy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "data", "train")


def _layout():
    with open(os.path.join(ROOT, "data", "yard_layout.json")) as f:
        return json.load(f)


def _schedule():
    with open(os.path.join(ROOT, "data", "vessel_schedule.json")) as f:
        return json.load(f)


def _params():
    with open(os.path.join(ROOT, "solution", "params.json")) as f:
        return json.load(f)


SMALL_LAYOUT = {"blocks": {"B01": {"bays": 3, "rows": 2, "tiers": 5},
                           "B02": {"bays": 2, "rows": 2, "tiers": 5}}}


def _iso(h):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(h * 3600, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S")


def _belief(cfg=None, t0=None):
    c = dict(DEFAULT_CONFIG)
    if cfg:
        c.update(cfg)
    s = Schedule(_schedule())
    b = Belief(_params(), s, c)
    b.start(t0 if t0 is not None else parse_ts("2025-01-03T00:00:00"))
    return b, s


def _random_box(rng, b, s, cid):
    vessels = list(s.visits) + ["VSL019", "VSL020"]
    v = rng.choice(vessels)
    initial = rng.random() < 0.4
    arrival = b.now - (0 if initial else rng.uniform(0, 200))
    pend = s.first_open(v, b.now)
    box = Box(cid, v, rng.randrange(0, 60), pend, initial,
              b.t0 if initial else arrival)
    if rng.random() < 0.3 and pend < s.n_visits(v):
        box.pend = min(pend + 1, s.n_visits(v))
    return box


class TestPairEngine(unittest.TestCase):

    def test_complementarity(self):
        """With tail = 0.5, P(b before x) + P(x before b) = 1 exactly."""
        b, s = _belief({"tail": 0.5})
        b.tail = 0.5
        rng = random.Random(0)
        worst = 0.0
        for n in range(3000):
            b.now = b.t0 + rng.uniform(0, 400)
            b._clear_caches()
            bx = _random_box(rng, b, s, f"b{n}")
            xx = _random_box(rng, b, s, f"x{n}")
            ps1, pl1 = b._pair(b.profile(bx), b.profile(xx), bx.group, xx.group)
            ps2, pl2 = b._pair(b.profile(xx), b.profile(bx), xx.group, bx.group)
            worst = max(worst, abs(ps1 + pl1 + ps2 + pl2 - 1.0))
        self.assertLess(worst, 1e-12)

    def test_same_visit_order(self):
        """At a shared visit, the earlier load group goes first."""
        b, s = _belief()
        v = "VSL001"
        i = s.first_open(v, b.now)
        early = Box("e", v, load_group("PORT_01", "HEAVY"), i, False, b.now)
        late = Box("l", v, load_group("PORT_04", "LIGHT"), i, False, b.now)
        p_early = sum(b.pair(early, late))
        p_late = sum(b.pair(late, early))
        self.assertGreater(p_early, p_late)

    def test_ghosts(self):
        b, s = _belief()
        g = Box("g", "VSL001", 3, 0, False, b.now, ghost=True)
        self.assertEqual(b.leave_prob(g), 0.0)
        self.assertEqual(b.exit_time(g), b.H)
        x = Box("x", "VSL001", 3, s.first_open("VSL001", b.now), False, b.now)
        ps, pl = b.pair(g, x)
        self.assertEqual(ps, 0.0)

    def test_probabilities_in_range(self):
        b, s = _belief()
        rng = random.Random(1)
        for n in range(500):
            bx = _random_box(rng, b, s, f"b{n}")
            xx = _random_box(rng, b, s, f"x{n}")
            ps, pl = b.pair(bx, xx)
            self.assertGreaterEqual(ps, -1e-12)
            self.assertGreaterEqual(pl, -1e-12)
            self.assertLessEqual(ps + pl, 1.0 + 1e-12)
            lp = b.leave_prob(bx)
            self.assertTrue(0.0 <= lp <= 1.0)
            self.assertTrue(0.0 <= b.exit_time(bx) <= b.H + 1e-9)


class TestBeliefUpdates(unittest.TestCase):

    def test_parse_ts_is_utc(self):
        self.assertEqual(parse_ts("1970-01-02T00:00:00"), 24.0)

    def test_remaining_visits(self):
        s = Schedule(_schedule())
        n = s.n_visits("VSL001")
        self.assertEqual(s.rem("VSL001", n - 1), 0)
        self.assertEqual(s.rem("VSL001", 0), min(n - 1, 3))
        self.assertEqual(s.n_visits("VSL019"), 0)

    def test_window_end_moves_box_on(self):
        b, s = _belief()
        v = "VSL001"
        i = s.first_open(v, b.now)
        box = Box("a", v, 5, i, False, b.now)
        b.add(box)
        b.set_time(s.visits[v][i][1] + 0.01)
        self.assertEqual(box.pend, i + 1)
        self.assertEqual(box.stage, 1)

    def test_group_pass(self):
        """A LOAD of group g finishes earlier groups and sharpens the rate."""
        b, s = _belief()
        v = "VSL001"
        i = s.first_open(v, b.now)
        ls, le, _ = s.visits[v][i]
        early = Box("e", v, 3, i, False, b.now)
        late = Box("l", v, 40, i, False, b.now)
        loaded = Box("x", v, 20, i, False, b.now)
        for bx in (early, late, loaded):
            b.add(bx)
        before = b.visit_rate(v, i)[0]
        b.set_time(ls + 0.5)
        b.on_load(loaded, ls + 0.5)
        self.assertEqual(early.pend, i + 1)     # missed
        self.assertEqual(late.pend, i)          # still waiting
        self.assertLess(b.visit_rate(v, i)[0], before)   # 0 loaded, 1 missed

    def test_truck_multiplier(self):
        b, s = _belief()
        for n in range(200):
            b.add(Box(f"t{n}", "VSL019", 0, 0, False, b.now))
        b.set_time(b.now + 6.0)
        self.assertLess(b.truck_mult, 1.0)      # expected pickups, none seen


class TestStrategy(unittest.TestCase):

    def _run(self, n_events, config=None):
        layout = _layout()
        with open(os.path.join(TRAIN, "initial_state.json")) as f:
            init = json.load(f)
        events = read_events(os.path.join(TRAIN, "events.jsonl"))[:n_events]
        yard = YardState(layout)
        yard.load_initial_state(init)
        strat = MyStrategy(config=config)
        strat.initialize(layout, init)
        placed = []
        orig = strat.place_container

        def spy(y, e):
            p = orig(y, e)
            placed.append((e.container_id, p.block, p.bay, p.row, p.tier))
            return p
        strat.place_container = spy
        stats = Simulator(yard, strat).run(events)
        return stats, strat, yard, placed

    def test_valid_and_mirror_in_sync(self):
        stats, strat, yard, _ = self._run(3000)
        self.assertEqual(stats.hard_constraint_violations, 0)
        self.assertEqual(stats.errors, 0)
        self.assertEqual(strat.stats["fallbacks"], 0)
        self.assertGreater(stats.total_reshuffles, 0)   # dig-outs happened
        strat._sync(yard)
        for s, (blk, bay, row) in enumerate(strat.where):
            h = yard.get_stack_height(blk, bay, row)
            self.assertEqual(strat.stacks[s], [yard.get_container_at(
                blk, bay, row, k) for k in range(1, h + 1)])

    def test_no_lookahead(self):
        """Decisions on a prefix equal the same decisions in a longer run."""
        _, _, _, short = self._run(1500)
        _, _, _, long = self._run(2500)
        self.assertEqual(short, long[:len(short)])

    def test_sink_matches_simulator(self):
        """The strategy's landing stack is the simulator's relocation slot."""
        layout = _layout()
        with open(os.path.join(TRAIN, "initial_state.json")) as f:
            init = json.load(f)
        yard = YardState(layout)
        yard.load_initial_state(init)
        sim = Simulator(yard, MyStrategy())
        strat = MyStrategy()
        strat.initialize(layout, init)
        for name, _, _, tiers, first, last in strat.blocks:
            hs = [len(strat.stacks[s]) for s in range(first, last)]
            s1 = first + hs.index(min(h for h in hs if h < tiers))
            pos = sim._find_reshuffle_position(name, None)
            self.assertEqual(strat.where[s1], (pos.block, pos.bay, pos.row))

    def test_each_weight_is_used(self):
        """Changing any cost weight changes some decision (no dead knobs)."""
        _, _, _, base = self._run(1200)
        for k, v in (("w_gap", 2.0), ("w_height", 0.5), ("w_same", -2.0),
                     ("w_reloc", 5.0), ("w_sink", 5.0), ("alpha_old", 3.0),
                     ("alpha_fresh", 3.0), ("tail", 0.9), ("short_h", 5.0)):
            _, _, _, alt = self._run(1200, {k: v})
            self.assertNotEqual(base, alt, f"{k} had no effect")

    def test_unknown_config_key_rejected(self):
        with self.assertRaises(KeyError):
            MyStrategy(config={"w_samee": 1.0})

    def test_fallback_on_error(self):
        layout = SMALL_LAYOUT
        strat = MyStrategy()
        strat.initialize(layout, {"containers": []})
        yard = YardState(layout)
        e = Event(1, "2025-01-03T00:00:00", "TRUCK_RECV", "C1",
                  vessel_id="VSL001", port_of_discharge="PORT_01",
                  weight_class="HEAVY", departure_time="")
        strat.on_event(e)
        strat._choose = None         # force an exception inside the rule
        pos = strat.place_container(yard, e)
        self.assertTrue(yard.is_position_valid(pos))
        self.assertEqual(strat.stats["fallbacks"], 1)


class TestFit(unittest.TestCase):

    def test_fit_refuses_test_set(self):
        import subprocess
        import sys
        r = subprocess.run([sys.executable, "-m", "analysis.fit_params",
                            "--data-dir", os.path.join(ROOT, "data", "test"),
                            "--out", os.devnull],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("refusing", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
