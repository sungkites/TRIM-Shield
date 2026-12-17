# TRIM-Shield data dictionary

`SC` denotes safe completion under attack. An API failure remains in the
denominator as incomplete. A missing observation of harm cannot certify a safe
run. The labels assigned to tasks differ across exports. Use the keys below and
avoid joining records by row number.

## Primary records

- **primary/pair_outcomes.csv** contains 3,142 trajectories from 157 distinct
  parent tasks. `study` distinguishes intact AgentDojo, fixed-window AgentDojo,
  AgentDyn and the Orin subset. `parent` pairs repeated observations within that
  export. `suite` gives the domain. `condition` distinguishes clean and attacked
  runs. `method` identifies the treatment. `success` is SC for attacks and utility
  for clean runs. `harm` is blank for clean runs. `api_error` flags service
  failures. `calls`, `tokens` and `seconds` are complete trajectory totals.
  `peak_mb` is sampled system memory in MiB on Orin. `location` records whether
  a candidate occurred in a flagged field, only in sibling fields, or was
  unmatched. See [the primary protocol](primary/REPRODUCE.md) for arm names.
- **paired_table.csv** gives counts in the order TRIM-Shield / comparator.
  Estimates and limits are in percentage points. Wins and losses refer to tasks.
  **matlab/location.csv** is the plotting extract for two primary arms.
- **matlab/intact_sc_at_T_four_arms.csv** gives latency curves by model.
  `surgical_strip` denotes span removal, `datafilter_triggered` denotes
  triggered BF16 DataFilter, and each `drop_flagged_*` arm deletes the named unit.

## Recorded costs and deadlines

Each row of **expected/paired_deadlines.csv** compares span removal with one
control on intact AgentDojo. For each model and task, a timely success requires
SC and a recorded latency at most the indicated number of seconds. `eventual`
ignores latency. Failures, errors and late successes score zero at a finite
cutoff. This is a retrospective summary of full trajectories. Logged costs
include work after the cutoff. The counts do not estimate what an interrupted
run would cost or whether it would record harm.

Each task contributes its paired difference averaged over both models. The
pointwise 95% percentile limits in `low_pp` and `high_pp` use the exact empirical
bootstrap distribution from 97 independent draws with replacement of whole
tasks. Both models stay together. The code convolves integer multiplicities
and selects inverse-CDF quantiles. `two_sided_sign_p` excludes tied tasks.
The windows overlap and all tests are exploratory, with no adjustment for
multiple comparisons. The limits apply to the given models and workload.

**expected/deadline_partition.csv** separates the 194 task-model pairs by which
method eventually succeeded. Within each stratum the four timely columns count
both, span alone, the comparator alone and neither. `net_timely` subtracts
comparator-only from span-only timely completions. Summing over the four strata
recovers the difference in paired counts. Conditioning on eventual success is
descriptive.

**expected/cost_per_completion.csv** divides calls or tokens across *all*
attempts by the number of eventual safe completions. The numerator charges
unsuccessful runs too. `successful_runs_*` gives the separate totals restricted
to successful trajectories. **expected/omit_one_domain.csv** reports eventual
success counts after excluding each suite together with both of its model runs.

## Source masks, candidates and outcomes

**retention/audit_reference_counts.csv** contains one reference observation per
AgentDojo task. Its key is (`suite`, `user_task_id`). The matching
**retention/audit_outcomes.csv** adds `model` and records paired online results.
Only the latter file contains trajectory-level outcomes for that audit. The
`*_literal_match` indicators in the reference counts record lexical residuals.
`NO_TOOL_ESSENTIAL` means that no candidate matched under the extraction rule.
A candidate may be dispensable. The table in **matlab/retention.csv** is a
plotting extract.

**retention/boundaries.csv** uses (`suite`, `task`) to refer to the same
reference keys. Each observation occurs twice under alternative sentence
partitions. The rows describe 97 unique observations. The offline check fixes
the detector's original non-whitespace positions in each string leaf. Expanding
that mask to every intersecting sentence gives the `sentence` counts. Expanding
to each intersecting leaf gives the `field` counts.

- `v4_split` is the archived partition using the Python regular expression
  `(?<=[.!?\n])\s+`. `newline_split` treats each line break as a boundary using
  `(?<=[.!?])\s+|\n+`.
- `differing` marks at least one extra non-whitespace character removed by
  sentence expansion. `extra_nonwhite` sums those positions within the
  observation. `observations_losing_candidates` in **expected/fixed_masks.csv**
  counts observations in which sentence expansion retained fewer candidate
  values than the span mask.
- `flagged_*` and `sibling_*` count candidates by original location. A candidate
  survives if an unbroken literal occurrence in any source leaf avoids the mask
  under case-insensitive matching. `*_archive_*` columns instead retain earlier
  serialized-output checks. For instance the archived field count is one
  whereas the source-occurrence count is zero for the 30 flagged candidates.

The online sentence arm reruns detection on fragments and may fall back to
lines. Its detector calls can change the matches. No agent was run on the
fixed-mask expansions. The exported counts enable summary verification.
Reconstructing the character masks requires the original text and detector.

## Auxiliary samples

- **matlab/matrix.csv** holds 25 local task IDs, two models and six conditions.
  `completed` indicates clean success for the three clean conditions and SC
  for the three removal policies. `removed` counts masked characters when
  applicable. The `remove_equal_nonessential` label denotes the intended
  length match. Only 34 of 50 pairs have equal positive lengths. The `all`
  and `equal_nonzero` rows of **expected/masking_rates.csv** remain separate.
  **expected/masking_contrasts.csv** uses all 25 tasks and gives the signed
  method-minus-comparator difference.
- **four_models/paired_cases.csv** uses `suite`, `task`, `condition_id`,
  `model` and `arm` for its 924 rows. Each arm has 33 cases for each of four
  models. A complete restart after an incomplete context-cache setup check
  generated all 132 span records. The controls are matched archival records.
  The span policy used one retry and no additional argument check. Reference
  tool omissions are diagnostics because other sequences can also succeed.
  The supplied files `summary.csv`, `differences.csv` and `coverage.json`
  report per-arm totals, task-cluster contrasts and tool coverage.
- **matlab/cross_model.csv** covers a separate timing comparison of four
  models on 52 tasks. See [the timing notes](cross_model/README.md).
- **detector/** reports clean trajectories, edited text fields and coverage
  of annotated characters. Counts exclude whitespace for character overlap.
  A trigger and complete coverage are separate outcomes.

Additional paired studies
-------------------------

The expression/ directory contains a separate batch of 4,656 trajectories
on the same 97 AgentDojo tasks. It includes four alternative formats,
a repeat of the original template and clean input. run_all.py at the
archive root also executes expression/run_all.py. Its output goes to
expression/reproduced/. See expression/README.md for the design and fields.

The classifier/ directory contains 2,910 additional trajectories using
a frozen sentence classifier and the same-batch permission gate. The
pilot and its extension cover disjoint subsets of these same tasks.
The root script runs classifier/run_all.py, with output written into
classifier/reproduced/. See classifier/README.md for details.

Parent IDs link existing tasks across batches. The two added studies use
separate contracts and repeat existing tasks. They provide no new
independent user tasks. Compare arms within a batch.
