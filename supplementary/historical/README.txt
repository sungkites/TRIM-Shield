TRIM-Shield
Supplementary data and statistical verification
================================================

Extract the complete archive to a writable directory. From that directory run

    python -B run_all.py

The analyses require Python 3.10 or later and only its standard library.
They run offline and write CSV tables to reproduced/. The first check compares
all distributed files with SHA256SUMS.txt. Keep the original line endings.
The final check compares seven reproduced tables with the copies in expected/.

Scope
-----

These files support the statistical analyses of recorded outcomes. They do
not re-execute an agent, regrade a trajectory or reconstruct an original
tool response. The archive contains numerical summaries, paired outcomes,
generic evaluation prompts and public benchmark identifiers. Model weights,
tool-output text, raw interaction logs and the benchmark runtimes are outside
this distribution.

Start with DATA_DICTIONARY.md for units, keys and interpretation. The file
protocol.txt describes the model calls, policies and study conditions. Study
populations overlap. For example, the intact and fixed-window protocols use
the same 97 AgentDojo tasks. Keep each comparison within its own protocol.

Analyses
--------

1. primary/verify_outcomes.py checks 3,142 rows, the paired design, the
   recorded costs and the primary contrasts. See primary/REPRODUCE.md for
   the eight output tables, handling of errors and confidence limits.

2. verify_tradeoffs.py reports the pointwise paired contrasts at 10, 15
   and 30 seconds and at unrestricted completion, the corresponding joint
   counts, costs per completion, the omission of each domain in turn and
   a fixed-mask sensitivity analysis. All are retrospective. No run was
   interrupted at a deadline. No new model calls were made for these checks.

3. verify_auxiliary.py checks the seven-arm, four-model comparison and
   the separate set of 208 timing pairs against their saved summaries.
   It also produces masking_rates.csv and masking_contrasts.csv.

4. Optional figure generation uses MATLAB R2018b or later. See
   matlab/README.txt. The Python analyses require no MATLAB installation.

The paired counts in paired_table.csv are a compact selection of contrasts.
The separate detector/ directory holds aggregate rule and annotation audits.
The external sample reuses 17 templates and 62 instructions across 1,054
responses. Literal overlap does not measure semantic safety.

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
