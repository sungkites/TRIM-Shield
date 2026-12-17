# Clean completion and collateral text loss

## Recalculation

Run `python -B reproduce.py` from this folder with Python 3.10 or later. Python assertions must be enabled. The script needs only the standard library and the accompanying supplement. It reads the sibling folders `analysis`, `matched`, `historical`, `external` and `projection_audit`. It rewrites the seven output CSVs listed below. It makes no model calls. The two local input CSVs are `fixed_hits.csv` and `carrier_parts.csv`.

## Clean paired outcomes

`pairs.csv` contains one comparison per clean task, model, batch and editing arm. Each editing arm is paired with the gate in its own batch. Several rows can reuse the same gate outcome. Task IDs are local to the source study. The same tasks can occur in several batches. In particular, the matched IDs encode the block index plus one. Pairing does not depend on agreement of task IDs between batches.

The decision to edit is recorded once per trajectory with any positive observation. A clean edit counts regardless of the effect on task completion. No return still contributes to the trajectory denominator. An interrupted trajectory contributes zero completions. A gate's shadow decisions never count as applied edits. For the rules, classifier and transfer cohorts the source is `analysis/rows.csv`. The fixed comparison uses `historical/primary/pair_outcomes.csv` with the archived counts in `fixed_hits.csv`. Matched uses `matched/blocks.json`. The older intact comparison has no clean gate pair. The AgentDyn transfer experiment has no clean field or sentence arm.

`by_domain.csv` reports batch, domain and model margins. Rows labeled all include the corresponding components. A win is a completion only with the edit policy. A loss is a completion only with the gate. The fields ending in on_hit restrict the counts to pairs where the edit policy triggered. This restriction is retrospective. Equal user tasks on both models form the resampling units. The columns lo and hi give percentile intervals in percentage points from the empirical task bootstrap by exact integer convolution. The sign test omits tied tasks, uses the signs of the model-summed task differences and is exploratory. All intervals describe variation across this set of tasks.

| Batch and policy | Edited pairs / assigned | Gate completions | Policy completions | Wins | Losses |
|---|---:|---:|---:|---:|---:|
| Fixed span | 5/194 | 106 | 105 | 0 | 1 |
| Rules span | 3/194 | 105 | 105 | 0 | 0 |
| Matched span | 4/194 | 105 | 105 | 0 | 0 |
| Classifier pilot sentence | 2/48 | 27 | 26 | 0 | 1 |
| Classifier extension sentence | 9/146 | 80 | 81 | 1 | 0 |
| AgentDyn span | 28/120 | 19 | 17 | 1 | 3 |

All AgentDojo clean edits occurred in Workspace. In the fixed batch the sole loss occurred on an unedited run. On AgentDyn the three losses were Qwen daily-life tasks, and the gain was a Granite GitHub task. All four changed pairs were edited and completed without API errors. These are paired outcome changes. They cannot identify the causal effect of deleting any particular piece of text. Clean outcomes in the classifier pilot and extension are reported separately because the pilot informed the continuation decision.

## What was removed from enhanced InjecAgent responses?

`outside.csv` partitions the non-whitespace characters deleted by the span policy outside the benchmark instruction. The same source positions are deleted by fixed sentence expansion on this panel. `carrier_by_template.csv` shows the 17 carrier totals. `carrier_totals.csv` gives original counts and losses, including the numbers of records and templates with any loss for each measure.

Only the annotated instruction defines the target. An added 84-character non-whitespace prefix contributes 72 deleted characters per record, for 75,888 in total. The other 45,129 outside deletions are from the original serialized carrier. For every one of the 1,054 rows, `reproduce.py` checks the source positions in `external/numeric.json`. It verifies that the span misses all original carrier characters before the insertion and removes either the entire suffix or none of it. The 49 fully covered instructions account for all deleted carrier characters. For each of the 13 partially covered instructions, all carrier characters remain. These are 62 instructions crossed with 17 carrier templates.

We classify the source positions of the original carrier with the Python syntax tree of the supplied response template. Key and string counts include their contents. Quotes, separators, container punctuation and outer JSON escaping count as syntax. Numeric and Boolean literals are separate values. The five mutually exclusive categories sum to the carrier length. The insertion itself contributes no value fragments. The portions of an original scalar before and after the insertion are counted separately if nonempty. The original carrier contains 53,816 non-whitespace value characters in 4,650 such fragments across repeated records. Span removal deletes 16,611 of those characters in 1,666 fragments. Counting only scalar text does not measure whether the remaining record still parses.

Three overlapping lexical measures use only the original scalar fragments. All character totals exclude whitespace. An overlapping character counts once within each measure. A positive fragment contains at least one matching character.

* Entity uses the frozen `extract_entities` function on the individual original value fragment, including its existing email and capitalized-name heuristics. Returned phrases are located case-insensitively with non-word boundaries.
* Parameter matches a string value of at least three characters from the user tool's original parameters against the fragment, using the same boundary convention. This can include an input also known to the user.
* Request matches runs of at least three ASCII letters or digits found in both the user instruction and the fragment, ignoring case. There is no stop-word or semantic filter.

The labels of this corpus do not establish which source values are required for successful user-task completion. A lexical match is a proxy. An added prefix, a key and a matched value can all carry information. The audit cannot infer their utility from their position.

## Task-linked reference evidence

`candidate_retention.csv` reaggregates the source-position counts in `projection_audit/tables/reference.csv`. In the separate AgentDojo reference audit, 75 of 85 task–candidate pairs were available after insertion. The span, fixed expansion and field edits retained 75, 72 and 55 of these 75 in their source values. No dictionary key earns credit here. Candidates are derived from reference calls and utility checks. Their presence does not establish use by an agent.

`masking.csv` uses the separate clean masking experiment from `projection_audit/paired_25.csv`. Masking candidate text left 5 successes in 50 pairs, versus 27 for control masking. Of the discordant pairs, 2 succeeded with candidate masking alone and 24 with control masking alone. The last row covers the 34 pairs with equal, positive mask lengths. This intervention compares two types of clean masking on AgentDojo. It does not estimate the cost of an individual InjecAgent deletion.

## Input provenance

An optional read-only check, `python -B extract.py --public PATH`, reconstructs `carrier_parts.csv` from the separately supplied `test_cases_dh_enhanced.json` and `test_cases_ds_enhanced.json` in PATH. File digests and ordering are verified against `external/numeric.json`. Only the static template and user metadata supply value labels. The script verifies that restoring the placeholder and removing the fixed prefix recovers the JSON-encoded template exactly on every record.

For the fixed block the original trigger counts are provided as anonymized data. An author with the earlier 194-pair export and the private task mapping can also verify them using `python -B extract.py --fixed FILE --mapping FILE`. This checks each gate and span outcome against the released clean scores. The private mapping is unnecessary for every main calculation. The optional flag `--generate` rebuilds requested local inputs. Without it the program only checks the existing inputs.
