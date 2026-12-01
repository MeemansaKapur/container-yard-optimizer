# Results

| File | What it is |
|---|---|
| `results.json`, `test_run.log` | **Final test run**, the single MyStrategy run on test: `python -m src.run --strategy solution.my_strategy.MyStrategy --data-dir data/test -o results/results.json -v` |
| `train_results.json`, `train_run.log` | The same strategy on train (in-sample for the fitted parameters) |
| `baselines/` | GreedyStrategy and RandomStrategy, one run each on train and on test |
| `train_analysis/` | Train-only evidence quoted in `docs/design.md`: data checks (`fit_params.txt`), reshuffle causes (`decompose.txt`), ablations (`ablation_*.json`) |
| `train_analysis/checks/` | The five train-derived check sets: every evaluation (`evals.jsonl`), reshuffle causes on warm starts (`decomp_warm_*.txt`), calibration (`calibration.txt`) |
| `unit_tests.log` | `python3 -m unittest tests.test_my_strategy -v` (16 tests) |
| `frozen_solution.sha1` | Hashes of `solution/` taken before the test run (`shasum -c results/frozen_solution.sha1`) |

| Strategy | Train | Test | Test reshuffles | Score (of 40) |
|---|---|---|---|---|
| Random (one run) | 0.8809 | 0.8463 | 8,164 | 10.0 |
| Greedy | 0.7873 | 0.7687 | 7,416 | 11.3 |
| **MyStrategy** | 0.5943 | **0.6041** | **5,828** | **18.4** |

## Reproduce the train evidence

```bash
python3 -m analysis.fit_params                       # data checks, writes solution/params.json
python3 -m analysis.decompose                        # reshuffle causes on train
python3 -m analysis.run_check --set w_sink=0         # one ablation (any DEFAULT_CONFIG key)
python3 -m analysis.evalkit build                    # five train-derived check sets
python3 -m analysis.evalkit run --name base --seeds 1 2
python3 -m analysis.decompose --set warm_g           # reshuffle causes on a check set
python3 -m analysis.calibration --set warm_g         # predicted vs observed departures
python3 -m unittest tests.test_my_strategy -v
```

The analysis scripts work on train or on check sets built from train; `fit_params`, `run_check` and `decompose` refuse `data/test`.
