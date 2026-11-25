"""Belief model: when and how each container is expected to leave the yard.

Competing exits per container:
  * ship loading  - a chance at each upcoming visit of its vessel; the visit's
                    load rate r ~ Beta(c(rem) * kappa, (1 - c(rem)) * kappa) is
                    shared by all boxes waiting for that visit;
  * truck pickup  - a piecewise-constant hazard on time in the yard;
  * never         - "ghosts" whose retrieval event was already seen before they
                    arrived.

Only past events are used. Standard library only.
"""

import math
from datetime import datetime, timezone

WEIGHT_RANK = {"HEAVY": 0, "MEDIUM": 1, "LIGHT": 2}
TRUCK_ONLY_DEFAULT = ("VSL019", "VSL020")


def parse_ts(s):
    """ISO-8601 timestamp -> hours since the epoch, read as UTC."""
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp() / 3600.0


def port_rank(port):
    """Alphabetical rank of a port code (PORT_01 < PORT_02 < ...)."""
    digits = "".join(ch for ch in port if ch.isdigit())
    return int(digits) if digits else 0


def load_group(port, weight):
    """Position in the fixed load order: port alphabetically, then H -> M -> L."""
    return port_rank(port) * 3 + WEIGHT_RANK.get(weight, 1)


class Schedule:
    """Load windows per vessel, in hours (UTC)."""

    def __init__(self, schedule_json):
        self.visits = {}   # vessel -> [(load_start, load_end, etd), ...]
        for v in schedule_json.get("vessels", []):
            rots = sorted(v.get("rotations", []), key=lambda r: r["load_start"])
            self.visits[v["vessel_id"]] = [
                (parse_ts(r["load_start"]), parse_ts(r["load_end"]),
                 parse_ts(r["etd"])) for r in rots]

    def n_visits(self, vessel):
        return len(self.visits.get(vessel, ()))

    def rem(self, vessel, i):
        """Visits of this vessel still to come after visit i (capped at 3)."""
        return min(self.n_visits(vessel) - 1 - i, 3)

    def first_open(self, vessel, t):
        """Index of the first visit whose load window has not ended at t."""
        vis = self.visits.get(vessel, ())
        for i, (_, le, _) in enumerate(vis):
            if le > t:
                return i
        return len(vis)

    def visit_at(self, vessel, t):
        """Index of the visit whose load window contains t (or None)."""
        for i, (ls, le, _) in enumerate(self.visits.get(vessel, ())):
            if ls - 1e-6 <= t <= le + 1e-6:
                return i
        return None

    def named_visit(self, vessel, departure_time):
        if not departure_time:
            return None
        etd = parse_ts(departure_time)
        for i, (_, _, e) in enumerate(self.visits.get(vessel, ())):
            if abs(e - etd) < 1e-3:
                return i
        return None


class Box:
    __slots__ = ("cid", "vessel", "group", "pend", "stage", "named",
                 "initial", "arrival", "ghost")

    def __init__(self, cid, vessel, group, pend, initial, arrival,
                 named=None, ghost=False):
        self.cid = cid
        self.vessel = vessel
        self.group = group
        self.pend = pend          # index of the first visit still to come
        self.stage = 0            # number of visits already missed
        self.named = named        # visit named by departure_time
        self.initial = initial    # starting-yard box (unknown history)
        self.arrival = arrival    # hours; t0 for starting-yard boxes
        self.ghost = ghost        # retrieval already happened: never leaves


class Belief:
    """Rates, truck hazard, online updates, pair probabilities and caches."""

    def __init__(self, params, schedule, cfg):
        self.p = params
        self.s = schedule
        self.cfg = cfg
        self.H = float(cfg["horizon_h"])
        self.short = float(cfg["short_h"])
        self.tail = float(cfg["tail"])
        self.truck_only = set(params.get("truck_only", TRUCK_ONLY_DEFAULT))
        self.bp = [float(b) for b in params["truck"]["breaks"]]
        self.c_rem = {int(k): v for k, v in params["rem"]["c"].items()}
        self.k_rem = {int(k): v for k, v in params["rem"]["kappa"].items()}
        self.now = 0.0
        self.t0 = None
        self.version = 0
        self.boxes = {}                 # cid -> Box (in the yard)
        self.waiting = {}               # (vessel, visit) -> set(cid)
        self.post = {}                  # (vessel, visit) -> [loaded, missed]
        self.passed = {}                # (vessel, visit) -> highest group loaded
        self.loaded_by_group = {}       # (vessel, visit) -> {group: loaded}
        self.closed = {}                # vessel -> visits already closed
        self.truck_mult = 1.0
        self.truck_obs = 0
        self.truck_exp = 0.0
        self._last_truck_t = None
        self._last_truck_upd = None
        self._clear_caches()

    # ----------------------------------------------------------------- caches
    def _clear_caches(self):
        self.prof_cache = {}
        self.pair_cache = {}
        self.exit_cache = {}
        self.leave_cache = {}

    def bump(self):
        self.version += 1

    # --------------------------------------------------------------- rates
    def visit_rate(self, vessel, i):
        """(mean, E[r^2]) of the shared load rate of visit i."""
        rem = max(self.s.rem(vessel, i), 0)
        c = self.c_rem[rem]
        k = self.k_rem[rem]
        a = c * k
        b = (1.0 - c) * k
        if self.cfg.get("online_rates", True):
            post = self.post.get((vessel, i))
            if post:
                a += post[0]
                b += post[1]
        n = a + b
        m = a / n
        return m, a * (a + 1.0) / (n * (n + 1.0))

    def truck_table(self, box):
        tr = self.p["truck"]
        if box.initial:
            if box.vessel in self.truck_only:
                return tr["initial_truckonly"]
            return tr["initial"]
        if box.vessel in self.truck_only and tr.get("placed_truckonly"):
            return tr["placed_truckonly"]
        return tr["placed"]

    def hazard_at(self, table, age):
        bp = self.bp
        k = len(bp) - 1
        for j in range(1, len(bp)):
            if age < bp[j]:
                k = j - 1
                break
        return table[k]

    # ------------------------------------------------------------- type keys
    def tkey(self, box):
        if box.ghost:
            return ("G",)
        age = self.now - box.arrival
        return (box.vessel, box.pend, box.initial, int(age // 6.0))

    # --------------------------------------------------------------- profile
    def profile(self, box, key=None):
        """Truck pieces [(t0, t1, h)] and load points [(t, visit, m, e2)]."""
        if key is None:
            key = self.tkey(box)
        pr = self.prof_cache.get(key)
        if pr is not None:
            return pr
        H = self.H
        if box.ghost:
            pr = ((), ())
            self.prof_cache[key] = pr
            return pr
        table = self.truck_table(box)
        mult = self.truck_mult if self.cfg.get("online_truck", True) else 1.0
        age0 = self.now - box.arrival
        pieces = []
        t = 0.0
        bp = self.bp
        while t < H - 1e-9:
            age = age0 + t
            nxt = H
            for b in bp:
                if b > age + 1e-9:
                    nxt = min(H, t + (b - age))
                    break
            pieces.append((t, nxt, self.hazard_at(table, age) * mult))
            t = nxt
        loads = []
        vis = self.s.visits.get(box.vessel, ())
        for i in range(box.pend, len(vis)):
            ls, le, _ = vis[i]
            if le <= self.now:
                continue
            mid = (max(ls, self.now) + le) / 2.0 - self.now
            if mid >= H:
                break
            m, e2 = self.visit_rate(box.vessel, i)
            loads.append((max(mid, 0.0), (box.vessel, i), m, e2))
        pr = (tuple(pieces), tuple(loads))
        self.prof_cache[key] = pr
        return pr

    # ------------------------------------------------------------ pair engine
    def pair(self, b, x, kb=None, kx=None):
        """(P_short, P_later) that b leaves before x."""
        if kb is None:
            kb = self.tkey(b)
        if kx is None:
            kx = self.tkey(x)
        if b.vessel == x.vessel:
            key = (kb, kx, b.group, x.group)
        else:
            key = (kb, kx)
        r = self.pair_cache.get(key)
        if r is None:
            r = self._pair(self.profile(b, kb), self.profile(x, kx),
                           b.group, x.group)
            self.pair_cache[key] = r
        return r

    def _pair(self, pb, px, gb, gx):
        H, short, tail = self.H, self.short, self.tail
        tb, lb = pb
        tx, lx = px
        times = {0.0, H}
        if short < H:
            times.add(short)
        for a, c, _ in tb:
            times.add(a)
            times.add(c)
        for a, c, _ in tx:
            times.add(a)
            times.add(c)
        pts = {}
        for t, vis, m, e2 in lb:
            pts.setdefault(t, [None, None])[0] = (vis, m, e2)
            times.add(t)
        for t, vis, m, e2 in lx:
            pts.setdefault(t, [None, None])[1] = (vis, m, e2)
            times.add(t)
        ts = sorted(x for x in times if 0.0 <= x <= H)
        J = 1.0
        ps = pl = 0.0
        ib = ix = 0
        prev = 0.0
        for t in ts:
            # truck competition over (prev, t)
            if t > prev:
                dt = t - prev
                mid = (prev + t) / 2.0
                while ib < len(tb) and tb[ib][1] <= mid:
                    ib += 1
                while ix < len(tx) and tx[ix][1] <= mid:
                    ix += 1
                hb = tb[ib][2] if ib < len(tb) else 0.0
                hx = tx[ix][2] if ix < len(tx) else 0.0
                hs = hb + hx
                if hs > 0.0:
                    surv = math.exp(-hs * dt)
                    gain = J * hb / hs * (1.0 - surv)
                    if mid <= short:
                        ps += gain
                    else:
                        pl += gain
                    J *= surv
                prev = t
            # load points at t
            pp = pts.get(t)
            if pp is not None and J > 0.0:
                a, c = pp
                gain = 0.0
                if a is not None and c is not None:
                    va, ma, ea = a
                    vc, mc, ec = c
                    if va == vc:            # shared visit: correlated, ordered
                        if gb < gx:
                            gain = J * ma
                        elif gb > gx:
                            gain = J * (ma - ea)
                        else:
                            gain = J * (ma - 0.5 * ea)
                        J *= (1.0 - 2.0 * ma + ea)
                    else:                   # exact tie, different visits
                        gain = J * (ma * (1.0 - mc) + 0.5 * ma * mc)
                        J *= (1.0 - ma) * (1.0 - mc)
                elif a is not None:
                    gain = J * a[1]
                    J *= (1.0 - a[1])
                else:
                    J *= (1.0 - c[1])
                if t <= short:
                    ps += gain
                else:
                    pl += gain
        pl += tail * J
        return ps, pl

    # ---------------------------------------------------- single-box summaries
    def _survival_walk(self, box, key):
        """(E[min(T, H)], P(T <= H)) for one box."""
        pieces, loads = self.profile(box, key)
        H = self.H
        if not pieces and not loads:
            return H, 0.0
        times = {0.0, H}
        for a, c, _ in pieces:
            times.add(a)
            times.add(c)
        drops = {}
        for t, _, m, _ in loads:
            drops[t] = drops.get(t, 1.0) * (1.0 - m)
            times.add(t)
        S = 1.0
        ex = 0.0
        prev = 0.0
        ip = 0
        for t in sorted(times):
            if t > prev:
                dt = t - prev
                mid = (prev + t) / 2.0
                while ip < len(pieces) and pieces[ip][1] <= mid:
                    ip += 1
                h = pieces[ip][2] if ip < len(pieces) else 0.0
                if h > 0.0:
                    e = math.exp(-h * dt)
                    ex += S * (1.0 - e) / h
                    S *= e
                else:
                    ex += S * dt
                prev = t
            d = drops.get(t)
            if d is not None:
                S *= d
        return ex, 1.0 - S

    def exit_time(self, box, key=None):
        if key is None:
            key = self.tkey(box)
        r = self.exit_cache.get(key)
        if r is None:
            r = self._survival_walk(box, key)
            self.exit_cache[key] = r
        return r[0]

    def leave_prob(self, box, key=None):
        if key is None:
            key = self.tkey(box)
        r = self.exit_cache.get(key)
        if r is None:
            r = self._survival_walk(box, key)
            self.exit_cache[key] = r
        return r[1]

    # ------------------------------------------------------------ bookkeeping
    def _wait(self, box):
        if box.vessel in self.s.visits and box.pend < self.s.n_visits(box.vessel):
            self.waiting.setdefault((box.vessel, box.pend), set()).add(box.cid)

    def _unwait(self, box):
        w = self.waiting.get((box.vessel, box.pend))
        if w is not None:
            w.discard(box.cid)

    def advance(self, box):
        """Box missed its pending visit: move to the next one."""
        self._unwait(box)
        box.pend += 1
        box.stage += 1
        self._wait(box)

    def add(self, box):
        """Register a box that is now in the yard."""
        if not box.ghost:
            # Loading already past this box's group at an open visit: missed.
            key = (box.vessel, box.pend)
            g = self.passed.get(key)
            if g is not None and box.group < g:
                box.pend += 1
                box.stage += 1
        self.boxes[box.cid] = box
        self._wait(box)

    def remove(self, cid):
        box = self.boxes.pop(cid, None)
        if box is not None:
            self._unwait(box)
        return box

    def start(self, t0):
        """First event of the run: anchor the clock and starting-yard boxes."""
        self.t0 = t0
        self.now = t0
        self._last_truck_t = t0
        self._last_truck_upd = t0
        for v, vis in self.s.visits.items():
            # visits that ended before the run: closed, nothing learned
            self.closed[v] = sum(1 for (_, le, _) in vis if le <= t0)
        for box in self.boxes.values():
            if box.initial:
                box.arrival = t0
        self.bump()

    def set_time(self, t):
        """Advance the clock; close load windows that ended."""
        if t < self.now:
            return
        self.now = t
        changed = False
        for v, vis in self.s.visits.items():
            i = self.closed.get(v, 0)
            while i < len(vis) and vis[i][1] <= t:
                for cid in list(self.waiting.get((v, i), ())):
                    box = self.boxes.get(cid)
                    if box is not None and box.pend == i:
                        self.advance(box)
                        changed = True
                i += 1
            if i != self.closed.get(v, 0):
                self.closed[v] = i
                changed = True
        if self.cfg.get("online_truck", True) and t - self._last_truck_upd >= 6.0:
            self._update_truck(t)
            changed = True
        if changed:
            self.bump()

    def _update_truck(self, t):
        dt = t - self._last_truck_t
        tot = 0.0
        for box in self.boxes.values():
            if box.ghost:
                continue
            tot += self.hazard_at(self.truck_table(box), t - box.arrival)
        self.truck_exp += tot * dt
        self._last_truck_t = t
        self._last_truck_upd = t
        k = float(self.cfg.get("truck_prior", 30))
        self.truck_mult = (k + self.truck_obs) / (k + self.truck_exp)

    def on_load(self, box, t):
        """A box was loaded at its visit.

        Loading has reached this box's group, so every earlier group is
        finished: their boxes still in the yard missed this visit and move on,
        and the finished groups' loaded/missed counts update the visit's Beta
        posterior (shared by the boxes still waiting there).
        """
        i = self.s.visit_at(box.vessel, t)
        if i is None:
            return
        key = (box.vessel, i)
        g = box.group
        pend = self.loaded_by_group.setdefault(key, {})
        pend[g] = pend.get(g, 0) + 1
        if not self.cfg.get("online_advance", True):
            return
        if self.passed.get(key, -1) >= g:
            return
        self.passed[key] = g
        post = self.post.setdefault(key, [0, 0])
        for gg in [gg for gg in pend if gg < g]:
            post[0] += pend.pop(gg)
        for cid in list(self.waiting.get(key, ())):
            ob = self.boxes.get(cid)
            if ob is None or ob.cid == box.cid or ob.pend != i:
                continue
            if ob.group < g:
                self.advance(ob)
                post[1] += 1
        self.bump()

    def on_truck(self, box):
        if not box.ghost:
            self.truck_obs += 1
