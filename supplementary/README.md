# TRIM-Shield numerical supplement

Extract this directory to a writable location. Run **python -B reproduce.py** with Python 3.10+ and NumPy. The verifier checks the manifest and works on a temporary copy. It runs the historical verifier, recomputes the paired analyses, compares tables, checks the decision formulas and prepares figure inputs. No network, GPU or external service is used.

## Additional checks in this version

No new trajectories enter the totals. The offline checks below reuse the same de-identified records.

* **table1.py** rebuilds the manuscript's first table from individual observations and checks the domain totals. **calendar_test.py** checks the four example edits and the deterministic criterion.
* **divergence.py** produces **pairs_r2.csv** and **paths_r2.csv**. The first compares requests, observations and final scores. The second counts wins, losses, interruptions and divergent pairs. A shared first response is counted only if one was returned. For the Minimax contrast, separate raw differences from edit differences. The historical matched arm named sentence implements Expand. The earlier rule arm named sentence implements Recheck.
* **clean/** gives the domain-specific edit rates and paired results on clean inputs. It includes a decomposition of deletions outside the external annotation, task-linked candidate retention and the equal-length masking contrast. See **clean/README.md** for the definitions.
* **decision_plan.md** and **replay.py** specify three rounds of held-out feedback on an existing response table. **feedback.csv** reports all 81 aggregate rows. Each _all column requires a safe completion in every round so far. Harm and error columns count at least one occurrence as a percentage of pairs. Flag and last refer to the current round. Results average over first choices and ties. The sign of gap_pp is local minus field. The exercise does not generate new text or query any model.

## Where each result comes from

* **scale/ledger.csv**, **requests.csv** and **by_condition.csv** give the experiment, domain, model, input and policy breakdowns behind the 11,640 trajectories. The 97 task IDs recur across experiments. Never add the totals of multiple views of the same episode. The first two panels are read from historical/primary. The next two use the rules and classifier rows in analysis/rows.csv. Only matched/blocks.json contributes the fifth panel. The other tasks, mask controls, hardware comparisons and transfer experiments are excluded. The two parts of scale.tex describe the same trajectories. This file is a table fragment for the article style.
* **scale/screen.csv** counts individual sentence occurrences, tool outputs and trajectories for the classifier study. A sentence can be repeated later or in another arm. Reusing a prediction does not remove that occurrence. The 1,940 trajectories assigned to editing include 80 without a sentence unit. The episode denominator includes them. The 8,007 tool outputs in this view exclude 3,978 gate outputs that appear in the full classifier request ledger. The classifier pilot is included in pooled workload and descriptive totals. The extension is the primary classifier comparison.
* **matched/** contains the frozen protocol, the additional subgroup note, the projection operator and the paired measurements. See its README for the audit. This paired inference batch predates the feedback replay.
* **analysis/** contains the per-episode outcome decomposition, task-weighted uncertainty, interactions and selection sensitivities. The intact subfolder gives a second view of historical intact records. Historical table numbers in inherited documentation refer to the original study.
* **robust/** gives the all-template and any-harm counts, the uniform subset calculation, the leave-one-instruction-out budget calibration and the finite game check. The game script directly enumerates all annotations of nested chains of up to eight non-whitespace positions for six distributions. Randomized losses use exact expectations. They are character counts under an explicit cost model.
* **projection_audit/** provides source-coordinate records, the frozen detector and compiler, candidate rules, matching tests, split conventions and 25-task masking controls. **external/** compares 1,054 matched pairs of benchmark files using 62 instructions on 17 carriers. These coordinates describe text before agent execution.
* **historical/** provides the original statistical reconstruction and its original evaluation denominators. The MATLAB inputs there are retained for historical checks. Use only **plots/** for the current figures. **provenance/** records model distributions and the two baseline adaptations.
* For the MATLAB figures, open plots/ and run **draw_revision** and **draw_screen**. In plots/base/ run **draw_trim_diagrams** and **draw_trim_figures**. MATLAB R2018b with Times New Roman was used. The script names use stable filenames, independent of the figure numbers assigned by LaTeX.

## Interpretation

Charged calls count successful inference responses per episode including a shared contract charged once to each policy. A rejected context request is listed separately. For the three paired batches the request ledger shows actual fresh responses including contracts, reused step responses and interrupted requests. Device time, charged tokens and distinct requests are different measurements. The unit for uncertainty on AgentDojo is the user task, retaining both agents and all relevant input forms in a resample.

All simulations were confined to benchmark environments. Analysis files contain numeric outcomes, task identifiers, digests and source geometry. The supplement supports statistical reconstruction from those records. Regenerating the full inference logs requires the upstream environments, original checkpoints and inference stack. No private conversations, model weights or service credentials are included.

