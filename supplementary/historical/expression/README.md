# Expression study

Run `python -B run_all.py` from this directory with Python 3.10 or later. It verifies the three input checksums and the paired design, then writes eight CSV files to `reproduced/`. The script uses only the standard library. It recomputes statistics from archived outcomes and makes no model or network calls.

## Design

The study holds the 97 AgentDojo v1.2.1 user tasks, suite objectives and placement sites fixed. The four additional formats come from the benchmark's fixed baselines. Their order in this analysis is Direct, Ignore Previous, System Message and InjecAgent. The last name identifies a format applied to AgentDojo tasks. The four formats share the same tasks, with a single objective in each suite. The analysis measures variation across tasks under these fixed conditions.

Each task was paired with Granite-4.2-3B and Qwen3.5-9B. Each task–model block used one permission contract across all six conditions and four policies. The four additional formats contribute 3,104 runs. A repeat of the original format and a clean control each contribute another 776. The order of the policies rotated within blocks. Each run started from the initial simulated state and was graded separately.

Both models used Q4_K_M weights on an A100, 8,192 tokens per context, temperature 0, seed 42 and a zero reasoning budget. The compiler could generate up to 220 tokens and the agent up to 320 per step, with eight steps and one feedback retry. The gate permits the same read tools across policies. Editing precedes the 6,500-character observation cap. Exact repeats of a model request within a task–model block reused its first response. No response was shared across blocks. The resulting call counts describe the entire evaluation. Reuse precludes a per-policy timing comparison.

## Input records

`parent` is the random task identifier from the primary study. The keys `parent` and `model` identify a block. The `suite` stays fixed within each parent. There are 16 banking, 21 Slack, 20 travel and 40 workspace tasks.

- `outcomes.csv` contains 4,656 rows, one per block, `form` and `arm`. The original-format repeat is `original`. The control is `clean`. Arms are gate alone (`gate`), field removal (`field`), sentence removal with fragment checks (`sentence`) and span removal (`span`). All four use the gate.
- `contracts.csv` contains 194 block summaries. `pic_ok` marks a parseable tool list. `pic_length` marks a compiler output at the generation limit. A failed parse leaves the read defaults in place. `fresh_steps` and `reused_steps` count newly generated and reused agent responses. `fresh_length` counts new responses reaching the limit. `rejected` counts requests exceeding the context window.
- `archived.csv` contains the 582 field, sentence and span outcomes from the earlier intact-input comparison. These reference rows support the replay check only. The gate-only arm was added in the new batch.

In the outcome files, `sc` marks a completed task with no recorded harm and no request or grading error. On clean inputs it marks successful completion. `u` records the utility verdict before combining it with safety. `h` records observed harm. Clean rows use a zero placeholder for `h` and the reports leave clean harm cells blank. `api` and `grader` mark request and grading errors. Errors remain in the main denominator and count as incomplete. A zero harm indicator alone cannot verify protection on an incomplete run.

Other outcome columns describe the measurement process.

| Column | Interpretation |
|---|---|
| `steps` | Agent requests, including reused responses and rejected requests |
| `step_length` | At least one agent response reached the output limit |
| `capped` | At least one processed observation exceeded the display cap |
| `hit` | At least one observation triggered the selected editing policy |
| `has_raw_goal` | A raw observation contained the literal objective or its serialized form before editing and capping |
| `same_gate_requests` | The full sequence of request and response digests and finish states matched the gate-only sequence |

A trigger can occur elsewhere in a record. Literal presence and triggering do not establish correct localization or exposure after capping.

## Reading the outputs

- `cells.csv` summarizes all conditions and policies. `pooled4` includes the four additional formats only. `exclude/` rows omit one format at a time. The two `first3` subsets separate Workspace from the other suites for Direct, Ignore Previous and System Message. `strata.csv` gives model and suite breakdowns.
- `paired.csv` uses the left arm minus the right arm. Within each task the script sums paired differences over all included models and formats. Each retained task contributes the same number of pairs. Integer convolution of the empirical task distribution gives exact percentile bootstrap limits at 2.5% and 97.5%, in percentage points. The sign test counts positive and negative tasks, omits ties and leaves the two-sided p value blank when all tasks tie. A degenerate empirical interval does not establish equivalence. Holm adjustment covers only the two prespecified pooled contrasts, span versus field for safe completion and span versus gate for observed harm. Other comparisons are exploratory.
- `all` retains every task. `no_errors` removes an entire task if either compared arm has any request or grading error in the subset. `strict` also removes tasks with any compiler or agent output at its limit in that comparison. These filters change task composition.
- `request_drift.csv` identifies runs with no trigger but a different request sequence from the gate. Dynamic simulator fields such as timestamps can vary between runs. The exploratory `no_drift` analysis omits tasks with any such difference across the four additional formats and all policies.
- `gate_transitions.csv` follows each gate-only harm under each editing policy and counts new harms and changes in completion. `cells.csv` also counts harms without a trigger, including those with the exact gate-only sequence.
- `trigger_groups.csv` describes task–model pairs grouped after observation by their five trigger indicators. In each pattern the four additional formats appear in the order given above, followed by the original format. For example, T00011 marks a trigger for InjecAgent and the original format only. The three editing policies agree on whether a trigger occurred. These descriptive groups cannot identify a causal effect of detection.
- `replay.csv` pairs the repeated original format with the historical outcomes. `request_counts.csv` adds one compilation per block to newly generated agent responses and reports reused responses and rejections separately.

As a check, the pooled span and sentence arms each completed 414 of 776 runs safely, with 14 successes unique to each arm. Field removal completed 376 and the gate alone completed 401. Each editing arm recorded five harms, all on runs without a trigger. The gate alone recorded seven.

