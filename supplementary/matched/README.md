# Matched boundary comparison

The final paragraph of protocol.md records the addition of the fifth policy before the experiment was frozen. The 97 tasks and two models each have a fresh contract shared by 10 trajectories. Original and clean inputs each use the gate, field, fixed expansion, span and deterministic minimax regret policy. The protocol is a time-stamped design on previously studied tasks. The later 17/8 analysis is exploratory.

## Measurements

blocks.json contains a list of paired task–model blocks. The contract, environment form and model requests are represented by hashes. Each step_log tuple gives a request fingerprint, answer fingerprint or null, stop type, reuse flag, prompt tokens and generated tokens. The compiler follows the same format. An identical failed context request can also reuse a failure. The scale/requests.csv ledger counts failed requests separately from successful reuse. The logical and actual entries in summary.json count request attempts including unsuccessful ones. They charge a single compiler invocation per block.

An observation stores hashes of raw text, the displayed result after capping and the decision summary. The decision digest covers a list of width and rendering comparisons rather than absolute positions. Raw equality plus the deterministic redactor establish a shared intervention. Each actions entry contains three nested non-whitespace widths followed by the selected index (0, 1, 2). All five arms compute these diagnostics. Only the selected arm alters the input. The gate records shadow scores without editing.

The variable serial indicates a rule hit anywhere in the serialized response. The variable window applies the rule to its first 2,400 characters. The three goal indicators are verbatim matches in the raw response, the short window and the displayed result. Shadow counts give checked actions and actions flagged by the optional provenance check. No shadow result changes execution.

## Recalculation

Run recompute.py and then detail.py. The first script checks pairing, repeated requests, identical responses and policy choices and produces paired tables. A complete-case row excludes both models of each task with an interruption or grading error in either arm. The intervals are the equal-tailed quantiles of the empirical paired task bootstrap calculated by convolution. The two overall sign tests are adjusted by Holm's method. Within-arm tests exclude tied tasks. Subgroup intervals are exploratory.

The first change audit stops at the first unequal observation hash. It checks the request prefix separately. A discrepancy before a shared raw observation can establish a rendering contrast is flagged conservatively as a break, including raw differences with identical final request histories. Spacing denotes equal deleted non-whitespace counts on that first differing display. A change in spacing or boundary markers can itself affect a request.

fingerprints.json binds source hashes, the simulator inventory and individual raw block hashes to the frozen manifest. evaluation_excerpt.py records the matched execution adapter with machine-specific launch code removed. It needs the simulator interface and is not used by the offline verifier. The frozen detector used by boundary.py is in projection_audit/frozen. The exact upstream model files are identified in provenance.


The checks.py script groups first changes, reports location counts with and without Travel, and computes conditional bounds for a hypothetical triggered rewrite on the clean gate trajectories. Under coupling, a serialized rule that never fires leaves the entire gate trajectory unchanged. Every other run contributes either zero or one clean success. The endpoints in conditional_clean.csv follow without running a rewriter or assigning outcomes to those runs. The no-hit premise requires identical requests, state evolution and screening before the first change. These endpoints apply only to the matched block, never to the historical timing comparison.
