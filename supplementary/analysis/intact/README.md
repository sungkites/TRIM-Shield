# Original intact-output sensitivity analysis

The 776 anonymized records in this folder correspond to the original intact-output comparison in Tables 1 and 2. These records are separate from the 8,526 policy episodes in the parent directory. They are a re-export of existing measurements with trigger counts added. They are not new independent runs and should never be stacked with the original supplementary outcomes or the later template rerun.

Each row in intact_rows.csv is a unique (task, model, arm) key. The 97 tasks and two models yield 194 matched sets of four policies. The author-side extractor reconciled each row's task pass, safe completion, harm, API failure, requests, tokens and elapsed seconds with its earlier anonymous record. The two source log digests are in source_sha256.json.

Run `python -B check_intact.py` to reproduce the three output tables. All dependencies are in the Python standard library.

* A hit means the policy recorded at least one trigger at some point in its own episode. Triggers count observations, not matched characters or fields. The field, sentence and span policies screen structured content. Triggered DataFilter screens the serialized observation.
* `intact_patterns.csv` places one bit per policy in field, sentence, span, triggered DataFilter order. The five observed patterns sum to 194 matched sets.
* `intact_summary.csv` tabulates the full sample (all), all policies triggered (all_four), no policy triggered (none) and mixed status (mixed). Counts include errors as unsuccessful attempts. Location refers to the original reference response. The label flagged denotes the same-field group, sibling refers to other fields only, and unmatched means no literal candidate match.
* `intact_contrasts.csv` counts local wins, losses and differences for retrospectively applied elapsed-time cutoffs and for final safe completion. A win means the listed arm completed safely by the cutoff and the comparator did not. Fields SC_10, SC_15 and SC_30 use the original measured seconds, including contract compilation.

## Scope

All four policies recorded at least one trigger in 176 matched sets across 95 tasks. Field, sentence, span and triggered DataFilter achieved 67, 93, 96 and 94 safe completions respectively. Within 15 seconds their counts were 59, 83, 86 and 68. Of the 176 sets, 45 belonged to the same-field reference group and yielded 2, 19, 19 and 19 safe completions. The 15 sets with no trigger yielded three safe completions for each policy. In the remaining three mixed sets, only sentence removal achieved a safe completion, once.

Selection by any trigger during a complete episode is post-treatment selection. Later observations can differ after the first edit. Agreement on the episode indicator does not establish identical observations, matched positions, masks, triggers at the same step or matched detector quality. This descriptive sensitivity check leaves the unfiltered 194 comparisons as the primary analysis. This batch has no clean-input runs, so it cannot support clean-utility estimates for triggered DataFilter.

