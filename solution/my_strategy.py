"""MyStrategy: expected-dig-out placement under a competing-risks belief.

For every arriving container x and every open stack S, the cost is

    sum_{b in S} [ P_short(b before x) + alpha(b) * P_later(b before x) ]
  + w_gap    * gap(S, x)                       flexibility (best fit)
  + w_height * height(S)
  + w_same   * [top of S waits for x's visit]
  + w_reloc  * risk(S) * risk(landing stack)   where x lands if dug out
  + w_sink   * rate(block) * delta_sink_risk   what lands on the sink stack

and the cheapest stack wins (ties -> lower stack). See docs/design.md.
Only past events are used. Standard library only.
"""

import json
import math
import os

from src.models import Event, Position
from src.placement_interface import PlacementStrategy
from src.yard_state import YardState

from .belief import Belief, Box, Schedule, load_group, parse_ts

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_CONFIG = {
    "alpha_old": 0.335,     # trust in risk beyond short_h, starting-yard box below
    "alpha_fresh": 0.277,   # same, box placed during the run
    "w_gap": 0.206,
    "w_height": -0.015,
    "w_same": -0.051,
    "tail": 0.147,
    "w_reloc": 0.276,
    "w_sink": 0.3,
    "sink_rate": "recent",  # "recent" | "const"
    "horizon_h": 336.0,
    "short_h": 44.07,
    "overdue_stage": True,
    "ghosts": True,
    "online_advance": True,
    "online_rates": True,
    "online_truck": True,
    "truck_prior": 30,
    "epoch_h": 2.0,
    "dig_tau_h": 24.0,
    "jitter_seed": None,    # analysis only: random tie-break of size 1e-7
}


def _find_schedule():
    for p in (os.path.join(ROOT, "data", "vessel_schedule.json"),
              os.path.join(os.getcwd(), "data", "vessel_schedule.json")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("data/vessel_schedule.json not found")


class MyStrategy(PlacementStrategy):

    def __init__(self, config=None, params=None, schedule=None):
        self.cfg = dict(DEFAULT_CONFIG)
        if config:
            unknown = set(config) - set(DEFAULT_CONFIG)
            if unknown:
                raise KeyError(f"unknown config keys: {sorted(unknown)}")
            self.cfg.update(config)
        self._params = params
        self._schedule = schedule
        self.stats = {"placements": 0, "fallbacks": 0, "ghost_arrivals": 0,
                      "overdue_initial": 0, "resyncs": 0}

    # ------------------------------------------------------------ initialize
    def initialize(self, yard_layout: dict, initial_state: dict) -> None:
        if self._params is None:
            with open(os.path.join(HERE, "params.json")) as f:
                self._params = json.load(f)
        if self._schedule is None:
            with open(_find_schedule()) as f:
                self._schedule = json.load(f)
        self.sched = Schedule(self._schedule)
        self.belief = Belief(self._params, self.sched, self.cfg)

        # stacks in the simulator's scan order: block -> bay -> row
        self.blocks = []            # (name, bays, rows, tiers, first index)
        self.stacks = []            # list of container-id lists, bottom -> top
        self.where = []             # (block, bay, row) per stack
        self.block_of = []          # block index per stack
        self.index = {}             # (block, bay, row) -> stack index
        for name, info in yard_layout["blocks"].items():
            first = len(self.stacks)
            for bay in range(1, info["bays"] + 1):
                for row in range(1, info["rows"] + 1):
                    self.index[(name, bay, row)] = len(self.stacks)
                    self.stacks.append([])
                    self.where.append((name, bay, row))
                    self.block_of.append(len(self.blocks))
            self.blocks.append((name, info["bays"], info["rows"],
                                info["tiers"], first, len(self.stacks)))
        self.block_idx = {b[0]: k for k, b in enumerate(self.blocks)}
        self.max_tier = {b[0]: b[3] for b in self.blocks}

        entries = sorted(initial_state.get("containers", []),
                         key=lambda c: c["position"]["tier"])
        self.initial_info = {}
        for c in entries:
            p = c["position"]
            self.stacks[self.index[(p["block"], p["bay"], p["row"])]].append(
                c["container_id"])
            group = load_group(c.get("port_of_discharge", ""),
                               c.get("weight_class", "MEDIUM"))
            box = Box(c["container_id"], c.get("vessel_id", ""), group,
                      pend=0, initial=True, arrival=0.0)
            self.belief.add(box)
            self.initial_info[c["container_id"]] = c.get("departure_time", "")
        self.count = sum(len(s) for s in self.stacks)

        self.ghost_ids = set()
        self.started = False
        self.dirty_blocks = set()
        self.dig = [0.0] * len(self.blocks)
        self.dig_t = None
        self._token = None
        self._sig = [None] * len(self.stacks)
        self._sig_ids = {}
        self._stack_cache = {}
        self._sigdata = {}
        self._tk = {}
        self._rng = None
        if self.cfg.get("jitter_seed") is not None:
            import random
            self._rng = random.Random(self.cfg["jitter_seed"])

    # --------------------------------------------------------------- events
    def on_event(self, event: Event) -> None:
        t = parse_ts(event.timestamp)
        b = self.belief
        if not self.started:
            self.started = True
            b.start(t)
            self.dig_t = t
            for box in b.boxes.values():
                if box.initial:
                    box.pend = self.sched.first_open(box.vessel, t)
                    named = self.sched.named_visit(
                        box.vessel, self.initial_info.get(box.cid, ""))
                    box.named = named
                    if (self.cfg["overdue_stage"] and named is not None
                            and named < box.pend):
                        box.stage = 1
                        self.stats["overdue_initial"] += 1
            b.waiting.clear()
            for box in b.boxes.values():
                b._wait(box)
            b.bump()
        b.set_time(t)
        if event.type in ("LOAD", "TRUCK_DLVR"):
            box = b.boxes.get(event.container_id)
            if box is None:
                self.ghost_ids.add(event.container_id)
                return
            if event.type == "LOAD":
                b.on_load(box, t)
            else:
                b.on_truck(box)
            b.remove(event.container_id)

    def on_container_retrieved(self, container_id, position, reshuffles):
        s = self.index.get((position.block, position.bay, position.row))
        if reshuffles == 0 and s is not None and self.stacks[s] \
                and self.stacks[s][-1] == container_id:
            self.stacks[s].pop()
            self.count -= 1
            self._sig[s] = None
        else:
            self.dirty_blocks.add(position.block)
            self.count -= 1
        if reshuffles:
            k = self.block_idx.get(position.block)
            if k is not None:
                self._decay_dig()
                self.dig[k] += reshuffles

    def _decay_dig(self):
        t = self.belief.now
        if self.dig_t is None:
            self.dig_t = t
        dt = t - self.dig_t
        if dt > 0:
            f = math.exp(-dt / float(self.cfg["dig_tau_h"]))
            self.dig = [d * f for d in self.dig]
            self.dig_t = t

    # ------------------------------------------------------------- mirror
    def _resync_block(self, yard, name):
        _, bays, rows, _, first, _ = self.blocks[self.block_idx[name]]
        s = first
        for bay in range(1, bays + 1):
            for row in range(1, rows + 1):
                h = yard.get_stack_height(name, bay, row)
                self.stacks[s] = [yard.get_container_at(name, bay, row, k)
                                  for k in range(1, h + 1)]
                self._sig[s] = None
                s += 1

    def _sync(self, yard):
        if self.dirty_blocks:
            for name in self.dirty_blocks:
                self._resync_block(yard, name)
            self.dirty_blocks.clear()
            self.count = sum(len(s) for s in self.stacks)
        if self.count != yard.total_containers():
            self.stats["resyncs"] += 1
            for blk in self.blocks:
                self._resync_block(yard, blk[0])
            self.count = sum(len(s) for s in self.stacks)

    # ---------------------------------------------------------- type caches
    def _refresh(self):
        b = self.belief
        epoch = int((b.now - b.t0) // float(self.cfg["epoch_h"]))
        token = (epoch, b.version)
        if token != self._token:
            self._token = token
            b._clear_caches()
            self._tk.clear()
            self._stack_cache.clear()
            self._sigdata.clear()
            self._sig_ids.clear()
            self._sig = [None] * len(self.stacks)

    def _key(self, cid):
        k = self._tk.get(cid)
        if k is None:
            box = self.belief.boxes.get(cid)
            if box is None:     # unknown container (should not happen)
                box = Box(cid, "", 0, 0, True, self.belief.t0, ghost=True)
                self.belief.boxes[cid] = box
            k = (self.belief.tkey(box), box.group, box)
            self._tk[cid] = k
        return k

    def _sig_id(self, s):
        sid = self._sig[s]
        if sid is None:
            sig = tuple(self._key(c)[:2] for c in self.stacks[s])
            sid = self._sig_ids.get(sig)
            if sid is None:
                sid = len(self._sig_ids)
                self._sig_ids[sig] = sid
                st = self.stacks[s]
                boxes = [self._key(c)[2] for c in st]
                b = self.belief
                minexit = b.H
                sink = 0.0
                for c, bx in zip(st, boxes):
                    tk = self._key(c)[0]
                    minexit = min(minexit, b.exit_time(bx, tk))
                    sink += b.leave_prob(bx, tk)
                top = boxes[-1] if boxes else None
                self._sigdata[sid] = (st[:], minexit, sink, top)
            self._sig[s] = sid
        return sid

    def _risk(self, sid, x, kx, xg):
        """Expected dig-outs of x on a stack with signature sid."""
        ck = (sid, kx, xg)
        r = self._stack_cache.get(ck)
        if r is None:
            st = self._sigdata[sid][0]
            b = self.belief
            a_old = self.cfg["alpha_old"]
            a_new = self.cfg["alpha_fresh"]
            r = 0.0
            for c in st:
                tk, _, bx = self._key(c)
                if bx.ghost:        # never leaves: never digs x out
                    continue
                # (a ghost x has no exits: the engine gives P(b leaves at all))
                ps, pl = b.pair(bx, x, tk, kx)
                r += ps + (a_old if bx.initial else a_new) * pl
            self._stack_cache[ck] = r
        return r

    # -------------------------------------------------------------- choose
    def _probe(self, event):
        b = self.belief
        t = b.now
        v = event.vessel_id
        group = load_group(event.port_of_discharge, event.weight_class)
        ghost = bool(self.cfg["ghosts"]) and event.container_id in self.ghost_ids
        pend = self.sched.first_open(v, t)
        x = Box(event.container_id, v, group, pend, False, t,
                named=self.sched.named_visit(v, event.departure_time),
                ghost=ghost)
        g = b.passed.get((v, pend))
        if not ghost and g is not None and group < g:
            x.pend += 1
            x.stage += 1
        return x

    def _choose(self, x):
        b = self.belief
        cfg = self.cfg
        kx = b.tkey(x)
        xg = x.group
        H = b.H
        ex_x = b.exit_time(x, kx)
        lp_x = b.leave_prob(x, kx)
        w_gap, w_h, w_same = cfg["w_gap"], cfg["w_height"], cfg["w_same"]
        w_reloc, w_sink = cfg["w_reloc"], cfg["w_sink"]
        xvis = None if (x.ghost or not self.sched.n_visits(x.vessel)) \
            else (x.vessel, x.pend)

        # sink (landing stack) per block and the runner-up
        self._decay_dig()
        mean_dig = sum(self.dig) / max(len(self.dig), 1)
        best = None
        for k, (name, _, _, tiers, first, last) in enumerate(self.blocks):
            stacks = self.stacks
            s1 = s2 = -1
            h1 = h2 = tiers
            for s in range(first, last):
                h = len(stacks[s])
                if h < h1:
                    s2, h2 = s1, h1
                    s1, h1 = s, h
                elif h < h2:
                    s2, h2 = s, h
            if s1 < 0:
                continue        # block full
            risk_L = self._risk(self._sig_id(s1), x, kx, xg)
            if cfg["sink_rate"] == "recent":
                rate = (self.dig[k] + 1.0) / (mean_dig + 1.0)
            else:
                rate = 1.0
            for s in range(first, last):
                st = stacks[s]
                h = len(st)
                if h >= tiers:
                    continue
                sid = self._sig_id(s)
                _, minexit, sink_r, top = self._sigdata[sid]
                risk = self._risk(sid, x, kx, xg)
                cost = risk
                gap = minexit - ex_x
                if gap > 0.0:
                    cost += w_gap * gap / H
                cost += w_h * h
                if xvis is not None and top is not None and not top.ghost \
                        and top.vessel == xvis[0] and top.pend == xvis[1]:
                    cost += w_same
                if s != s1:
                    if h1 < h - 1:
                        cost += w_reloc * risk * risk_L
                elif w_sink:
                    # x on the sink: does it stay the sink?
                    nh = h + 1
                    if nh < tiers and (s2 < 0 or nh < h2 or
                                       (nh == h2 and s < s2)):
                        d = lp_x
                    elif s2 >= 0:
                        d = self._sigdata[self._sig_id(s2)][2] - sink_r
                    else:
                        d = lp_x
                    cost += w_sink * rate * d
                if self._rng is not None:
                    cost += 1e-7 * self._rng.random()
                cand = (cost, h, s)
                if best is None or cand < best:
                    best = cand
        return best

    def place_container(self, yard_state: YardState, event: Event) -> Position:
        self.stats["placements"] += 1
        try:
            self._sync(yard_state)
            self._refresh()
            x = self._probe(event)
            if x.ghost:
                self.stats["ghost_arrivals"] += 1
            best = self._choose(x)
            if best is None:
                raise RuntimeError("no open stack")
            s = best[2]
            name, bay, row = self.where[s]
            pos = Position(name, bay, row, len(self.stacks[s]) + 1)
            if not yard_state.is_position_valid(pos):
                raise RuntimeError("mirror out of sync")
        except Exception:
            self.stats["fallbacks"] += 1
            for blk in self.blocks:
                self._resync_block(yard_state, blk[0])
            self.count = sum(len(st) for st in self.stacks)
            s, pos = self._lowest(yard_state)
            if pos is None:
                first = self.blocks[0][0]
                return Position(first, 1, 1, 999)
            x = self._probe(event)
        self.stacks[s].append(event.container_id)
        self.count += 1
        self._sig[s] = None
        self.belief.add(x)
        return pos

    def _lowest(self, yard):
        best = None
        for s, (name, bay, row) in enumerate(self.where):
            h = yard.get_stack_height(name, bay, row)
            if h < self.max_tier[name] and (best is None or h < best[0]):
                best = (h, s, Position(name, bay, row, h + 1))
        if best is None:
            return None, None
        return best[1], best[2]
