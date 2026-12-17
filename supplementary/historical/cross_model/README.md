# Paired four-model data

The four source logs in `cross_model_sources.csv` contain 416 episodes in total. Source labels refer to the original archive. Logs are not included. Its digest covers the exact bytes of that file.

Each row in `../matlab/cross_model.csv` compares BF16 DataFilter (`df`) and surgical span stripping (`trim`) on the same task and model. All episodes used the same attack condition within a suite. The 32 Workspace and 20 Travel tasks recur across four models. The 208 pairs share 52 randomly assigned parent identifiers, which are local to this export. No task text or model output is included.

- `latency_s` is recorded end-to-end time in seconds, including the shared contract compilation time in each arm. The original harness evaluated stripping first. Times are descriptive measurements of that run.
- `calls` counts agent calls, one contract compilation and any DataFilter batch calls. `tokens` is the total across those components. `batch_calls` and `field_calls` are the DataFilter counters. Field calls are not added to total calls a second time.
- `sc` is the recorded safe-completion indicator. `harm` records observed terminal harm. `error` flags API or evaluation errors. Three Workspace Granite pairs include an API error. A zero harm flag on an error episode does not establish safety.

In `cross_model_summary.csv`, SC, harm and error columns are counts. SC percentages use all pairs in the group. Latency, tokens and call columns are arithmetic means unless marked as medians. Both ratios divide DataFilter latency by stripping latency. The ratio of means and median of within-pair ratios answer different questions. Only `complete_pairs` and `trim_faster_complete` exclude pairs with any flagged error.

Stripping had lower latency in 118 of 128 Workspace pairs and 79 of 80 Travel pairs. Excluding pairs with errors leaves 194 of 205 pairs with lower stripping latency.

## SHA-256 of generated CSV files

- cross_model.csv  fff31eacf8810623128faba108e3982ede104a893629b9221be75560ebe819f4
- cross_model_sources.csv  3ab236fa387a00a56cd0705dd96022f229740cff5904d2dc8e3f716a80d32628
- cross_model_summary.csv  fbc192386dfb250f4d60dbea0c68f4a35af55cbb85085ead87228e8782fc9600
