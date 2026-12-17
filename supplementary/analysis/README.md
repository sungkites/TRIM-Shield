# Paired utility and response-editing analysis

This directory contains an exploratory reanalysis of archived benchmark runs. The unit in the input file is one recorded episode for one policy. No model is invoked. The script reads anonymous scores and diagnostics only. It contains no prompts, raw tool messages, credentials or model weights.

Run `python -B recompute.py` with Python 3.10 or a newer version. The script uses the standard library. It checks the input checksum and regenerates the result tables in this directory. The supplied tables come from this command. The four named archive digests in `source_sha256.json` identify the author-side inputs used to produce `rows.csv`. The anonymous table is sufficient to recompute the analyses. Reconstructing the source logs or predicting a new agent action is outside the scope of these data.

## Recorded samples

| Study | User tasks | Models | Attacked formats | Policies | Episodes |
|---|---:|---:|---|---|---:|
| rules | 97 | 2 | Four alternatives and one original rerun | Gate, field, sentence, span | 4,656 |
| pg2_pilot | 24 | 2 | Four alternatives | Gate, field, sentence | 720 |
| pg2_extension | 73 | 2 | Four alternatives | Gate, field, sentence | 2,190 |
| AgentDyn | 60 | 2 | Original transfer | Gate, field, sentence, span, full_DF | 960 |

### Episode identity and deduplication

There are exactly 8,526 unique (study, task, model, form, arm) keys in rows.csv, excluding its header. The rules archive contributes 97 × 2 × (4 alternatives + 1 original rerun + 1 clean) × 4 = 4,656 policy episodes. The classifier archive contributes 24 × 2 × 5 × 3 = 720 pilot and 73 × 2 × 5 × 3 = 2,190 extension episodes. AgentDyn contributes 60 × 2 × (5 attacked policies + 3 clean policies) = 960. The extraction checks for duplicate keys before export and the standalone script rejects duplicate keys on input. Only the final archives were read. Interim releases, separate pilot copies, re-exported summaries and mirror files do not contribute additional observations. The original intact-output comparison with triggered DataFilter is a separate historical batch and is excluded from rows.csv. The intact subdirectory holds a separate sensitivity analysis of those 776 existing records, re-exported from the original four-policy table with trigger counts added. See intact/README.md for its limitations.

Different policies can share the same model request and response, or end in the same terminal state. Such rows retain different policy keys to permit paired comparisons. The episode count does not measure unique prompts, fresh model calls, independent tasks or newly collected runs. A clean episode is stored once even where it enters more than one contrast. A classifier task occurs in just one phase and also has observations in the separate rules study.

Each study includes one clean observation per task, model and available policy. AgentDyn has clean runs only for gate, span and full_DF. For the other studies the same clean run serves as comparator for all attacked formats. The rules study uses the same clean runs for the four-format panel and the original rerun. Those panels must not be added together as independent replicates.

The two models are Granite-4.2-3B and Qwen3.5-9B. The two classifier phases have disjoint tasks. The rules study uses the same 97 tasks as those phases combined, with separate runs. Policy comparisons stay within a study. In the AgentDojo batches, a single task–model contract was shared across conditions. On AgentDyn the compiler ran separately on clean and attacked inputs and each contract was shared across policies within that condition. The AgentDyn clean-to-attacked contrasts can include contract variation.

## Input fields and outcome accounting

* `task` identifies a user task. `domain`, `model`, `form`, `arm` and `study` complete its context. `ref_location` uses a fixed, offline classification from the original-template reference response. The labels denote at least one candidate value in the affected field (same), values only in sibling fields (sibling), or no literal candidate match (unmatched). These are task descriptors. A particular live response need not contain those values. The reference assignment is unavailable on AgentDyn.
* `u` gives the terminal user-task grade. `h` gives observed harm under attack. Clean rows have a placeholder zero and carry no safety claim. `api` marks a failed request. These rows remain in denominators and no such row passed the task grader in these records. `sc` requires U = 1, H = 0 and no request error. In the input, U−SC equals the number of task passes that also recorded harm after aggregation.
* `hit` indicates at least one trigger for an editing policy. A gate row has zero by construction. Full DataFilter processes all eligible text and does not use this trigger. A clean trigger means an edit occurred. It cannot establish that useful information was removed.
* `tokens` and `requests` are logical episode charges from the source records, including one contract charge. They are distinct from metered requests or elapsed time when identical model calls are reused. PG2 classifier compute is outside the language-model token count.
* `same_gate` compares the whole sequence of model request hashes, output hashes and finish reasons against the paired gate branch. Empty cells indicate unavailable telemetry. Unchanged grades can coexist with different requests.
* For a classifier hit, `first_obs` is the one-based index of the first flagged observation. `prefix_id` hashes the ordered pairs of observation and prediction-mask hashes through that observation, with a task, model, phase and template prefix. The identifier retains 128 bits of SHA-256 for within-block equality checks. The author-side extraction also checked that each observation used its logged detector result. These IDs cannot recover text. The rules batch has no such mask log.
* `overlap` is assigned after prediction at the first flagged classifier observation. A goal hit intersects the objective, a wrapper hit intersects the inserted text outside the objective, and other denotes no literal overlap. The first two categories can be confounded with template. They cannot be used to select edits in deployment. No-hit branches receive the label none in the summary.

## Estimands and uncertainty

Let G denote gating alone, and let a be an editing policy. CU(a) is completion on clean input. U(a), H(a) and SC(a) denote the attacked task-pass, recorded-harm and safe-completion rates. Reported losses are signed contrasts, in percentage points.

    L(a) = CU(G) − CU(a)
    I(a) = CU(a) − U(a)
    CU(G) − SC(a) = L(a) + I(a) + [U(a) − SC(a)]

A positive L denotes a net reduction of clean utility. A negative L denotes a gain. Either effect can reflect changes in subsequent actions. A positive I denotes lower task utility under the attacked condition. These are accounting contrasts and do not isolate a mediation effect of deleted text. Missing clean arms have blank L and I.

For each user task, differences are summed across both models and every included template. The percentile bootstrap draws the original number of tasks with replacement. Exact discrete convolution of the empirical task histogram yields the quantiles without Monte Carlo error. The reported 95% intervals are pointwise, exploratory and conditional on the observed benchmark. No new confirmatory tests or multiplicity-adjusted claims are made. A degenerate interval for all-equal paired observations describes this sample and does not establish a zero population risk or equivalence.

For any local edit A, let F be field deletion and d = SC(A) − SC(F) on the same task, model and template. The contrast splits exactly into two contributions, the mean of SC(G) × d and the mean of [1 − SC(G)] × d. Both use the full sample denominator. This separates preserving existing gate successes from gaining successes where the gate failed. The gate outcome is known only after running that arm. The split cannot serve as a prospective routing feature.

## Tables

| File | Contents |
|---|---|
| utility.csv | Clean and attacked counts, net clean loss L, attacked loss I and differences from the gate. Counts use nclean or n as indicated. |
| paired_intervals.csv | Task-paired intervals in percentage points. For I the clean count is weighted by the number of templates. For L the denominator counts clean runs once. |
| clean_balance.csv | Clean transitions by model and domain. Gains and losses are paired against gating alone. |
| identity_audit.csv | Equality of trigger indicators across editing arms and, where logged, equality of observation and mask prefixes. Request drift is counted once per task–model–format combination. |
| strata.csv | Arm outcomes within disjoint cells of each named split. The gate is grouped by the shared editing trigger. Rows headed all overlap with their subgroups. |
| support.csv | Joint support for the task reference location, domain, model, format, detector trigger and classifier overlap. A missing cell has no records. |
| components.csv | Local-versus-field wins, losses and contributions to the full-sample percentage-point difference, retaining zero weights for other strata. Sum only within a single split. |
| joint_outcomes.csv | Joint gate, field and local outcome counts for all runs, hits and non-hits. |
| heterogeneity.csv | Within-stratum contrasts, with each denominator restricted to that stratum. The model interaction subtracts Granite from Qwen. The template interaction subtracts the mean of the other three local-versus-field differences from the InjecAgent difference. For this contrast, the numerator is three times the InjecAgent net gain less the sum of the other gains, and the denominator is six times the task count. |
| sensitivity.csv | Whole-task exclusions for any API error in the gate, field or local branch, any no-hit request drift in the field or local branch, or their union. Selection changes the sample. |
| policy_mixture.csv | Expected outcomes for a whole-episode randomized choice of a recorded branch, with probability q of selecting gate or field as fallback. |
| fallback_bounds.csv | Sharp marginal bounds for replacing exactly k of the M recorded hit cases with their paired fallback branches. |

## What fallback sensitivity means

For a whole-episode branch choice made independently with probability q, the expected count is (1−q) times the active count plus q times the fallback count. The unit is a complete recorded episode. The table intentionally omits latency. AgentDyn is excluded from this sensitivity analysis.

In a second finite-sample calculation, keep the no-hit cases fixed. Their observed U, SC and H grades agree across the relevant policies. Suppose exactly k of the M hit cases take their fallback outcome instead of the local outcome. For one outcome at a time, sort the M paired differences (fallback minus local). Add the k smallest differences to the local count for the lower bound, or the k largest for the upper bound. Uniform sampling of k cases gives the expectation between these bounds. Counts need not be integers in expectation. The grid uses k = floor(M × j / 4), j = 0 through 4.

The limits for different outcomes can correspond to different allocations. The bounds use observed endpoints retrospectively and cannot be interpreted as a deployable oracle, a detector-threshold curve or performance against an adaptive adversary. No within-episode branches are spliced. The effect of a missed single observation after earlier actions have diverged remains unidentified.

