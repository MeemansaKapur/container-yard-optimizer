# Container Yard Placement: Design Document

**Summary.** For each arriving container, MyStrategy estimates, with a competing-risks model, how many boxes in each open stack will leave before it (each forces a reshuffle), and picks the stack with the lowest expected count after small corrections. On test: **5,828 reshuffles (0.604 per retrieval), 21.4% fewer than Greedy**, 0 violations, score 18.4 / 40.

## 1. Approach and why it was chosen

A container x on stack S is dug out once for each box b below it that leaves first; dug-out boxes mostly return to the same stack (71% on train), so these add up. Every open stack is scored; the cheapest wins, ties to the lower stack:

```
cost(S, x) =  Σ_b∈S [ P_≤44h(b before x) + α(b) · P_>44h(b before x) ]   expected dig-outs of x
            + 0.206 · gap(S, x)                                          flexibility (best fit)
            − 0.015 · height(S) − 0.051 · [top of S waits for x's visit] height; category stacking
            + 0.276 · risk(S) · risk(block's sink)                       landing risk
            + 0.3 · rate(block) · Δ sink risk                            sink term
```

- **α** discounts predictions beyond 44 h, where the model is weakest: 0.335 if the box below is from the starting yard, 0.277 if it was placed during the run.
- **gap** is how much later the earliest-leaving box below is expected to leave than x, divided by the 14-day horizon. It keeps long-stay stacks for long-stay boxes.
- **Relocation terms.** The simulator puts each dug-out box on the first lowest stack of its block, called the *sink*. The landing-risk term charges the risk of x being dug out onto a risky sink. The sink term charges placing x on the sink itself (the change in its 14-day leave risk), scaled by the block's recent dig-outs (24 h decay).

**Probability model** (`solution/belief.py`). Each container has three competing exits:
- **Ship:** a chance at each remaining visit of its vessel. All boxes waiting for a visit share its load rate, drawn from a Beta distribution with mean c(rem) and concentration κ, so pairs are correlated. Loading order inside a window is fixed (§3).
- **Truck:** a piecewise-constant hazard on time in yard, with breaks at 12, 24, 48, 96, 168 and 336 h.
- **Never:** ghosts (§3).

P(b before x) is computed exactly by walking both boxes' merged timelines, with shared visits handled jointly. A unit test checks that P(b before x) + P(x before b) = 1 to within 1e-12.

**Online updates (past events only).** Once loading reaches a group, waiting boxes of earlier groups have missed: they move to their next visit, and the finished groups' counts sharpen the visit's rate. A closed window moves every box still waiting on. A Gamma–Poisson multiplier, (30 + observed)/(30 + expected), tracks the truck pace every 6 h.

**Why this approach.** Beyond vessel and visit, nothing known at arrival says much about a container's fate (§3), so this is deciding under uncertainty, not classification. An explicit model handles censoring, correlated loading and the load order, stays explainable, and is fast enough to score every stack; exact optimisation is out, as the relocation problem is NP-hard even offline [4].

## 2. Prior work it draws on

- **Online stacking rules [1]** place containers by departure-time class. This cost keeps that structure, with fitted pairwise probabilities in place of classes.
- **Category stacking [2]** treats same-category containers as interchangeable. Here that is the same-visit bonus.
- **Weight-based rules for export containers [3]** follow the loading order. Here shared visits use the observed order: port, then HEAVY → MEDIUM → LIGHT.
- **Also used:** NP-hardness of the blocks relocation problem [4]; a cross-entropy search for the weights [5] (§4); censoring of load windows that run past the end of the data, not counting them as misses [6].

## 3. Patterns in the training data

**The data.** Train has 20,592 events (10,385 placements, 10,207 retrievals) and starts with 4,800 boxes in 9,600 slots. The schedule has 18 ship vessels with 1–4 visits each and two truck-only vessels. All findings are from train only (`analysis/fit_params.py`, `analysis/decompose.py`).

| Finding | Evidence | Used for |
|---|---|---|
| **Load rate depends on visits remaining** | 0.249 / 0.369 / 0.495 / 0.681 with 3 / 2 / 1 / 0 visits to come, close to 1/(rem+1). Spread around c(rem) is small: κ = 18.3, against 6.8 for one pooled rate | Prior from the published schedule; works for vessels never seen loading |
| **`departure_time` is a weak guide** | Of 9,052 placed non-ghost boxes whose `departure_time` matches a visit, 8,882 name the first upcoming one, but only 39% leave on it (overall 48% ship, 17% truck, 35% still in the yard at the end) | Visits are chances |
| **Load order is fixed** | Ports alphabetical in 19 / 19 windows; 0 weight-order violations in 5,667 consecutive load pairs | Exact order at shared visits |
| **Truck pickups follow time in yard** | Placed: 2.4–3.3 per 1,000 h for 48 h, then 0.6–0.7. Starting yard: 0.2–0.8 | Piecewise hazard |
| **Little else predicts fate** | Within a vessel, port and weight move the ship share no more than noise (0.022 / 0.020 against 0.026–0.028); source slightly more (0.031 against 0.023) | No classifier |
| **Ghosts** | Each ID is retrieved once. 1,333 placements (12.8%) had their retrieval *before* arrival; the simulator skips it and they never leave | Flagged as permanent |
| **Where reshuffles come from** (MyStrategy) | Fresh train run: 52.5% ours, 25.3% starting-yard on starting-yard, 22.2% moved by dig-outs. Test-like warm starts (§4): **55–64% starting-yard on starting-yard**, 22–27% ours, and 85–87% of our blockers never leave (almost none are ghosts) | Limited headroom (§7) |

## 4. Key design decisions, trade-offs and rejected alternatives

**Checks.** `analysis/evalkit.py` builds five train-derived checks: an out-of-sample split (fit days 1–10, score days 11–20) and four warm starts imitating test's starting yard (a Greedy- or Random-filled yard exported at day 7, 10 or 13, then replayed with parameters fitted up to that day). The strategy scores **0.7711** (seeds 1–2) and 0.7723 (fresh seeds 3–4). The tie-break alone moves single checks by up to 0.011, so mean differences under about 0.005 are noise.

**Weights** come from an earlier cross-entropy search [5] on checks built the same way. The ablation below switches each component off on the full train run; being in-sample, it shows direction, not size.

| Change (train; full strategy = 0.5943) | Reshuffles / retrieval | Difference |
|---|---|---|
| Ghost flag off | 0.6158 | +0.0215 |
| Gap term off | 0.6089 | +0.0146 |
| Sink term off | 0.6014 | +0.0071 |
| Online learning off | 0.5997 | +0.0054 |
| Landing-risk term off | 0.5976 | +0.0033 |
| Sink term not scaled by recent dig-outs | 0.5972 | +0.0029 |
| Gap, height, same-visit, landing-risk and sink terms all off | 0.6339 | +0.0396 |

**Decisions and trade-offs.**
- **Score every stack**, not a shortlist; caching keeps a full scan to about 5 ms.
- **Rate by visits remaining**, not per vessel: it pools data and covers unseen vessels.
- **α < 1** trades some accuracy on long-staying boxes for robustness where the model is weakest.
- **One κ for all levels:** per-level estimates rest on a few visits each (rem = 3 alone gives 235).

**Rejected alternatives.**
- **Trusting `departure_time` as exact:** only 39% of boxes leave on the named visit.
- **A fate classifier:** too little signal (§3).
- **Monte-Carlo lookahead with `snapshot()`/`restore()`:** sampling our own model adds nothing over the exact pair calculation, at far higher cost.
- **Re-fitting starting-yard truck rates on mid-run yards** (tried after the test run, on the checks only). The model under-predicts their truck pickups (11% predicted, 18–20% observed for boxes with no ship visit left on warm_g; `analysis/calibration.py`), but a refitted table did not improve decisions (0.7720 against 0.7723 on fresh seeds). Not adopted.

**Safety and the rules.** Each position is re-checked with `is_position_valid`; an error or invalid choice falls back to the lowest stack (used 0 times on train). The strategy sees only the schedule, the starting yard and past events, never the event file. `src/` is unmodified; standard-library Python; UTC timestamps.

**Unit tests** (16, all passing; `tests/test_my_strategy.py`). They check:
- **no look-ahead:** placements on a prefix of the events equal the same placements in a longer run
- **the probability engine:** pair complementarity, value ranges, load order and ghosts
- **online updates:** window ends, group passes and the truck pace
- **the strategy:** valid positions, the mirror in sync after dig-outs, the sink matching the simulator's slot, every weight affecting decisions, and the fallback path
- **the fit:** it refuses the test set

## 5. Time and space complexity per placement decision

S ≤ 1,920 open stacks, h ≤ 5 tiers, B ≈ 10–15 timeline breakpoints per pair, N ≈ 5–7k containers.
- **Time:** the worst case is O(S · h · B), about 1.4 × 10⁵ operations. In practice a decision is two O(S) passes (find each block's sink, then score), mostly cache hits: pairs are cached by container type and stack scores by (contents, arrival type), refreshed every 2 simulated hours or when beliefs change. Measured on test: 46 s for 19,508 events, about 4.7 ms per placement including simulator work.
- **Bookkeeping:** O(V) per event (V = 20 vessels); O(N) at window ends, group passes and truck updates; O(block) to re-read the mirror after a dig-out.
- **Space:** O(N + S + cached pairs).

## 6. Results against the baselines

| Reshuffles per retrieval (lower is better) | Train (days 1–20) | **Test (days 21–40)** | Test reshuffles | Score (of 40) |
|---|---|---|---|---|
| RandomStrategy (one run; it is unseeded) | 0.881 | 0.846 | 8,164 | 10.0 |
| GreedyStrategy | 0.787 | 0.769 | 7,416 | 11.3 |
| **MyStrategy** | 0.594 \* | **0.604** | **5,828** | **18.4** |

\* In-sample: the model's parameters were fitted on train.

- On test, MyStrategy makes 21.4% fewer reshuffles than Greedy and 28.6% fewer than Random.
- It had 0 constraint violations, 0 errors and 0 placement failures; the reshuffle score is 8.4 / 30.
- **Context.** The scorer's comments expect Greedy at about 0.71 and departure-time rules at 0.30–0.40. Here Greedy measures 0.769, and in test-like yards over half of all reshuffles are fixed by the starting yard (§3), so those levels are out of reach.
- **Test use:** MyStrategy ran on test exactly once, after the code was frozen (hashes in `results/frozen_solution.sha1`). Greedy and Random ran once each for this table. No decision used a test result, and the fitting and analysis scripts refuse the test directory.

## 7. Limitations and next steps

- **Irreducible chance.** Which boxes a visit takes, when trucks come and which never leave can't be known at arrival.
- **A fixed floor.** In test-like yards, more than half of all reshuffles are starting-yard boxes blocking each other, which no placement can change (a quarter on a fresh train run).
- **Quirks.** Ghost handling relies on retrievals recorded before arrival (a data error in a real terminal); the relocation terms exploit this simulator's fixed relocation rule.
- **Shared evidence.** The ablation uses the fitted days, and all five checks are built from train's same 20 days.

**Next steps.**
1. Plan each ship's discharge burst as one assignment problem.
2. Detect starting-yard boxes that will almost surely stay, as a safe base for ghosts and long-stay boxes.
3. Add more independent checks (other cut days, a train-calibrated synthetic generator) to bring the noise floor below 0.005.

## References

1. Borgman, B., van Asperen, E., Dekker, R. (2010). Online rules for container stacking. *OR Spectrum* 32(3), 687–716. https://doi.org/10.1007/s00291-010-0205-4
2. Dekker, R., Voogd, P., van Asperen, E. (2006). Advanced methods for container stacking. *OR Spectrum* 28(4), 563–586. https://doi.org/10.1007/s00291-006-0038-3
3. Kim, K. H., Park, Y. M., Ryu, K.-R. (2000). Deriving decision rules to locate export containers in container yards. *European Journal of Operational Research* 124(1), 89–101. https://doi.org/10.1016/S0377-2217(99)00116-2
4. Caserta, M., Schwarze, S., Voß, S. (2012). A mathematical formulation and complexity considerations for the blocks relocation problem. *European Journal of Operational Research* 219(1), 96–104. https://doi.org/10.1016/j.ejor.2011.12.039
5. Rubinstein, R. Y., Kroese, D. P. (2004). *The Cross-Entropy Method: A Unified Approach to Combinatorial Optimization, Monte-Carlo Simulation and Machine Learning.* Springer. https://doi.org/10.1007/978-1-4757-4321-0
6. Kaplan, E. L., Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association* 53(282), 457–481. https://doi.org/10.1080/01621459.1958.10501452

*All six DOIs were checked against Crossref on 2026-11-26.*
