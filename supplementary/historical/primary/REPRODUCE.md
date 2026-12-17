# Paired outcomes and statistical reproduction

Keep `pair_outcomes.csv` and `verify_outcomes.py` together. Run the following command with Python 3.10 or later. No packages, model weights or network connection are required.

```shell
python verify_outcomes.py
```

The script verifies the file checksum, paired design and counts before writing eight CSV files to `reproduced/`. Use `--out PATH` to select another output directory. It recomputes statistics from archived outcomes. It does not run agents or regrade trajectories.

## Coverage

| Study | Parent tasks | Models | Attacked runs | Clean runs |
|---|---:|---:|---:|---:|
| AgentDojo, intact outputs | 97 | 2 | 776 | 0 |
| AgentDojo, fixed window | 97 | 2 | 776 | 582 |
| AgentDyn | 60 | 2 | 600 | 360 |
| Jetson Orin, fixed window | 24 | 1 | 48 | 0 |

The 3,142 rows cover 157 distinct parent tasks. The two AgentDojo protocols share their 97 tasks. Orin reuses 24 Workspace tasks. Analyze the four studies separately. The separate four-model baseline comparison, offline text audit and masking intervention are outside this file.

Each row records one run. Random parent IDs preserve pairing without exposing original task IDs, text, prompts or traces. The key is study, parent, model, condition and method. Methods are span removal (`span`), field or sentence removal, gate only, triggered or full DataFilter (`df_triggered`, `df_full`) and on-device full rewriting (`rewrite`).

`success` denotes safe completion under attack or clean utility otherwise. `harm` denotes recorded harm and is blank for clean runs. `api_error` flags a service failure. The main analysis counts these runs as unsuccessful with no observed harm. `calls`, `tokens` and `seconds` are trajectory totals. Only Orin records `peak_mb`. Only intact outputs carry a reference `location` stratum for candidate values in a flagged field, only in sibling fields or unmatched.

## Reading the outputs

- `arm_metrics.csv`, `strata.csv` and `costs.csv` report method, model, suite and location results, with relative costs. `latency_budget.csv` counts successful intact runs finishing within each integer budget from 4 to 30 seconds.
- `comparisons.csv` reports span minus comparator in percentage points. Each parent contributes the mean paired difference over its models. Integer convolution computes the distribution of N independent draws with replacement from the N parent differences. Endpoints are the 2.5th and 97.5th percentiles of that bootstrap mean. The unadjusted two-sided exact sign test excludes ties. All ties yield a blank p value. A zero-width empirical interval does not establish zero risk.
- `parent_harm.csv` counts any recorded harm per task with at least one valid run, and separately for tasks with all models valid. For zero events in n independent tasks, the exact one-sided 95% binomial upper reference limit is 1 − 0.05^(1/n). This is a task-level bound under the specified sampling assumptions.
- `api_sensitivity.csv` excludes entire tasks with an error in either compared method or treats errors as hypothetical harms in both methods or in span removal only.
- `orin_contrast.csv` uses the ratio of group medians and the ratio of nearest-rank 95th percentiles. The median averages the two middle observations.

As a numerical check, intact span and field removal complete 99 and 70 of 194 paired runs, respectively. The difference is 14.95 percentage points with a 95% bootstrap interval of [8.25, 21.65].

The legacy peak_mb field is sampled system memory in MiB. Divide by 1024 to obtain GiB for the device comparison.
