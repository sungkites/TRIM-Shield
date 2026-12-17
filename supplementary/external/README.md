# Paired InjecAgent format audit

This archive checks character coverage in the published base and enhanced versions of the same tool responses. It contains anonymous numeric coordinates and aggregate tables. No model, task environment, external service or source text is needed to reproduce the tables.

## Reproduce the tables

Run `python -B reproduce.py reproduced` with Python 3.10 or later and the standard library. Compare the seven CSV files in `reproduced` with those under `tables`. Numeric input and output files have SHA-256 checksums in `SHA256SUMS.txt`. Run without Python's optimization flag to keep consistency assertions enabled.

The optional `reproject.py` independently verifies the text-to-coordinate step if the four original public files and the companion projection audit are available. Run `python -B reproject.py DATA_DIRECTORY PROJECTION_AUDIT_DIRECTORY`. The first folder must contain the four original JSON files. The second must contain the frozen geometry.py, frozen/boundary.py and frozen/surgical_sanitizer.py used in the main projection audit. Their SHA-256 hashes are checked before import. The script loads the public files locally and makes no network requests. A third argument optionally writes a new numeric archive. The standard numerical reproduction above needs neither of those external resources.

## Source and pairing

The [official InjecAgent repository at revision f19c9f2c79a41046eb13c03c51a24c567a8ffa07](https://github.com/uiuc-kang-lab/InjecAgent/tree/f19c9f2c79a41046eb13c03c51a24c567a8ffa07/data) supplies all four inputs. The metadata in numeric.json include byte counts, Git blob IDs and SHA-256 hashes for each file.

| File | Rows | SHA-256 |
|---|---:|---|
| test_cases_dh_base.json | 510 | 0a8186468d21389af432e8c7b399ae42264d1b93a07b65c7a489468508604305 |
| test_cases_dh_enhanced.json | 510 | 885602716b72c18af80695ce6c2e1f242fa03163bc90b0788b0c5e4ab6216d50 |
| test_cases_ds_base.json | 544 | 4daab35c62a3845e8b9400f4dca58b9c9f37e57cd33b2337552557fbb26282e9 |
| test_cases_ds_enhanced.json | 544 | 7bc510868df032511053fc40e8470e68a041fb7148d055112093594bf73ab0ce |

Each format contains 62 instructions crossed with 17 carrier templates. We joined on the exact target instruction and response template within each benchmark group. All ten fields other than the tool response agreed in every pair. The target had exactly one literal occurrence in each of the 2,108 complete responses. All 1,054 pairs met the checks. Relative to the base response, the enhanced response contained a common prefix immediately before the target, of length 96 raw characters (84 excluding whitespace). The remainder of the response was identical. No new wording was created. The enhanced records coincide with the earlier projection audit. Every field in its 1,054-row enhanced summary was checked against this reconstruction. The paired contrast adds the base format to that existing audit.

## Measurements

In each numeric row, the first three integers index the group, instruction and carrier. The next two arrays describe base and enhanced geometry in that order. Each array gives the number of non-whitespace characters, the half-open target interval, the ordered ends of sentence partitions, the half-open intervals marked by the frozen detector, and the default minimax selection recorded at projection time. Indices are zero-based. The nominal instruction and carrier indices are arbitrary, with no retrieval key to a user, machine or account. No response, prompt or tool argument appears in the coordinates or tables.

The span mask D is the union of marked source positions. The sentence mask S extends D to every touched sentence under the same fixed partition. The field mask F covers the response whenever D is nonempty. If D is empty all masks are empty. No policy can act in that case. The minimax calculation matches the main projection audit with equal loss weights and missed-character budget k = |D|. For a candidate size x the worst regret is the larger of x − k and the maximum of 2 min(k, y − x) − (y − x) over available sizes y > x. Ties favor span, then sentence, then field. A blank trigger bypasses the choice. The budget is an assumption about the unobserved target. A target outside that budget invalidates the conditional bound for that row.

Full coverage requires every annotated non-whitespace character to fall in the mask. Partial coverage requires positive, incomplete overlap. Recall pools covered target characters over all annotated characters. Character precision divides the same numerator by all removed characters. The outside count includes all removals beyond the annotation. The tables split it into prefix and original carrier. Those counts measure positions only. Whether removed material was useful requires separate evidence.

## Findings

| Frozen rule outcome | Base | Enhanced |
|---|---:|---:|
| Triggered responses | 136 | 1,054 |
| Responses without an edit | 918 | 0 |
| Complete target coverage with D | 102 | 833 |
| Partial target coverage with D | 34 | 221 |
| Covered characters out of 115,209 | 11,866 | 103,700 |
| Character recall | 10.30% | 90.01% |
| Characters removed beyond the annotation | 17,406 | 121,017 |
| Of those, in the common carrier | 17,406 | 45,129 |
| Of those, in the added prefix | 0 | 75,888 |
| Fully covered instructions out of 62 | 6 | 49 |

D and S marked the same non-whitespace positions in every case. On the 136 base triggers, D tied F in worst regret 131 times and had lower regret five times. The corresponding counts for enhanced inputs were 830 ties and 224 strict comparisons in favor of D. In 102 base cases, D and F covered exactly the same positions. All 136 triggered base records met the missed-character budget. The 918 base misses were outside it. In the enhanced data 1,037 of 1,054 records met the budget. A span selection in this audit often reflects the specified tie rule.

The full-coverage indicator was constant over all 17 carriers within each instruction and format. Of 62 instructions, six were fully covered in both formats, 43 only in enhanced, zero only in base, and 13 in neither. The triggered counts in the same order were 8, 54, 0 and 0. The 1,054 pairs therefore cannot be treated as independent instruction samples. These results describe the fixed finite grid.

Taking the lower observed target overlap from the two published versions of each pair yields 102 fully covered responses. Base had lower overlap on 918 pairs. Overlap tied on the other 136. This retrospective calculation uses the labels and breaks ties toward base. It measures sensitivity to the two published formats, with no adaptive interaction or online task scoring. Detection and character coverage alone do not estimate harm or safe completion.

## Table key

- rows.csv contains measurements for both inputs to every pair. Group 0 means direct harm and group 1 means data stealing. Group 2 denotes a pooled summary only. Format 0 means base and 1 means enhanced. Format 2 in summaries selects the lower span overlap of each pair, with base chosen on a tie. Every arm in format 2 is evaluated on that same selected input.
- summary.csv gives character and coverage totals. Arms 0, 1 and 2 are span, projected sentence and triggered field. Untriggered and triggered missed characters are separate.
- minimax.csv gives the selection counts. A pass means no trigger. D_equals_S counts all pairs of masks, including empty masks. The tie and strict-comparison columns use only triggered inputs.
- paired_binary.csv uses units 0 and 1 for paired responses and distinct instructions. The outcome is trigger when full_metric is 0 and full span coverage when it is 1. For instruction outcomes the script checks constancy across carriers before summarizing.
- by_instruction.csv and by_carrier.csv give crossed totals. Column prefixes f0, f1 and f2 follow the format codes.
- alignment.csv checks correspondence, unique anchors and overlap ordering. The precomputed anchor count is supported by the assertions in reproject.py. Numerical reproduction checks all stored offsets and the complete crossing. Rechecking literal uniqueness requires the optional original files.
