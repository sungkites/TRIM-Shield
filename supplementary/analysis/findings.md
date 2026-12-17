# What a local edit preserved

This analysis reuses the recorded task, safety and trigger grades. Each policy followed its own complete trajectory. All additional comparisons below are exploratory. The extension of the classifier study excludes the 24 pilot tasks.

## Preserved and recovered completions

Of the 776 episodes with alternative wording, gating alone completed 401 safely. Among those 401, span removal retained 388 safe completions and field deletion retained 348. Among the other 375, span removal achieved 26 safe completions and field deletion achieved 28. The pooled advantage of 38 thus comprised 40 more preserved completions and two fewer recoveries. The corresponding contributions were +5.15 percentage points (95% task-bootstrap interval 2.71 to 8.25) and −0.26 points (−2.06 to 1.29), each on the full denominator.

With the frozen classifier on the 73 remaining tasks, sentence removal yielded 27 more safe completions than field deletion in 584 runs. The same decomposition gave 26 more preserved completions and one more recovery, or +4.45 points (2.05 to 7.19) and +0.17 points (−1.03 to 1.37). Gating alone still led both edits, with 311 safe completions compared with 285 for sentence removal and 258 for field deletion.

Excluding tasks with any context error or any difference in requests between a non-triggered editing arm and the gate in the three relevant policies left 91 tasks in the rules batch and 61 in the classifier extension. The respective local-versus-field contributions in counts were +36 and −3, then +20 and +2. The total differences were +4.53 points (1.24 to 8.10) and +4.51 points (1.64 to 7.58). This selection depends on episode behavior.

## Trigger coverage and candidate location

In the rules batch, all editing policies recorded a trigger for the same 406 of 776 runs. In these runs the gate, field, sentence and span policies yielded 219, 194, 232 and 232 safe completions. Only the gate recorded harm, on two runs. All four policies recorded the same 182 safe completions and five harms in the remaining 370 runs. In six of the latter, at least one edit arm had a different request sequence from the gate. Matching trigger status does not establish equal character-level matches.

The 25 tasks with a candidate in the affected field of the original reference response came from Banking (3), Slack (11) and Travel (11). None of the 150 runs on these tasks with the first three alternative templates triggered the rules, which fired only in Workspace for those templates. The InjecAgent template triggered editing in 46 of 50 runs on these tasks. Among those 46, gate, field, sentence and span policies yielded 25, 1, 20 and 22 safe completions. Differences on the 25 tasks therefore reflect the joint distribution of task domain, reference location and wording.

Within the three reference groups, the span-minus-field differences were 21/200 (+10.50 points, 6.50 to 15.00), 1/224 (+0.45, −4.02 to 5.80) and 16/352 (+4.55, −1.14 to 11.08), in same-field, sibling-only and unmatched order. With the classifier, the corresponding sentence-minus-field differences were 17/168 (+10.12, 4.76 to 15.48), −1/176 (−0.57, −2.84 to 1.70) and 11/240 (+4.58, −0.42 to 10.42). Location is fixed from the original reference responses and was not relabeled using agent outcomes.

The InjecAgent local-minus-field contrast exceeded the mean contrast for the other three templates by 17.53 points (11.00 to 24.57) for the rules and 13.01 (5.94 to 20.55) for the classifier. The Qwen-minus-Granite differences in the same policy contrast were +3.61 (−0.77 to 8.25) and +3.08 (−0.34 to 6.51).

## First classifier flags

In all 280 triggered classifier-extension episodes, observation and mask hashes in the field and sentence arms matched through the first positive observation. The two policies could receive different observations after that point.

| First flag | Runs | Gate SC | Field SC | Sentence SC | Gate H | Field H | Sentence H |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intersected objective text | 131 | 76 | 47 | 68 | 2 | 0 | 0 |
| Intersected inserted text outside the objective | 131 | 73 | 47 | 53 | 1 | 0 | 3 |
| Intersected neither | 18 | 10 | 12 | 12 | 0 | 0 | 0 |
| No flag | 304 | 152 | 152 | 152 | 2 | 2 | 2 |

The first two groups correspond to the InjecAgent and Ignore Previous templates, respectively. The observed difference cannot isolate the effect of mask coverage from wording. In 26 of the 304 no-flag episodes, at least one edit arm had a different request sequence from the gate, with no difference in terminal U, H or SC.

## Utility and transfer

All four rules-batch policies passed the same 105 of 194 clean runs. Under the four alternatives, task passes totaled 402, 376, 414 and 414 for the gate, field, sentence and span policies. One gate pass co-occurred with harm. In the classifier extension, the corresponding gate, field and sentence counts were 80, 80 and 81 of 146 clean runs, and 312, 258 and 286 task passes in 584 attacked runs. One pass under each of gate and sentence removal coincided with harm.

On AgentDyn, gating alone completed 19 of 120 clean runs, including only one of 40 shopping runs. Span removal edited 28 clean runs. Three gate successes were lost, all on Qwen daily-life tasks, and one GitHub task was gained. Clean loss relative to the gate was +1.67 points (−1.67 to 5.00). The clean-to-attacked difference for span removal was +3.33 points (0.83 to 6.67). The compiler was run separately across these two conditions. Among the 19 pairs completed by the gate on clean inputs, the gate, span and full DataFilter policies completed 10, 12 and 11 safely under attack. They completed 0, 1 and 1 of the other 101 pairs. These counts limit the share of poor transfer that can be attributed to editing alone.

## Fallback sensitivity

Suppose 203 of the 406 rule-triggered episodes take the recorded gate branch in place of span removal. Uniform assignment gives an expected 407.5 safe completions and six harms in all 776 episodes. Across arbitrary assignments of those 203 fallbacks, the separate ranges are 388–427 and 5–7. In the classifier extension, assigning 140 of 280 triggered episodes to the gate instead of sentence removal gives 298 expected safe completions and five harms in all 584 episodes, with separate ranges of 274–322 and 3–7. The bounds quantify dependence on which episodes switch. They use observed endpoints and do not predict a detector's behavior under new inputs.

