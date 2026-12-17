# TRIM-Shield: Choosing deletion boundaries to protect tool-using agents from prompt injection

## Abstract

An injected instruction can occupy the same field of a tool response as the information an agent needs. Deleting the field removes both. **TRIM-Shield** fixes tool permissions before the first response and removes suspect passages without an extra model call. We derive the worst-case regret of widening a deletion from a detected span to its enclosing sentence or field, given a bound on how much text the detector missed. To isolate the effect of the boundary, we hold detector matches and replacement text fixed. We count a completion as safe when the agent fulfills the user's request without causing the specified harm. Across 97 AgentDojo tasks and two language models, the agents completed 97 of 194 runs safely after span deletion, 98 after sentence expansion and 74 after field deletion. Span deletion improved safe completion over field deletion by 11.86 percentage points (95% confidence interval 5.67 to 18.56). In 34 paired runs where a candidate task value survived insertion in the affected field, span deletion yielded 17 safe completions and field deletion yielded three. One of four alternative wordings accounted for 35 of the 38 additional completions with span deletion over field deletion. Local deletion preserves useful information when a detector locates the injected passage and the surrounding text still contains a value the agent can use.

## Overview

<p align="center">
  <img src="figures/fig1_arch.png" width="95%" alt="Calendar note example comparing field deletion and span deletion">
</p>

<p align="center">
  <img src="figures/fig2_method.png" width="95%" alt="TRIM-Shield pre-exposure intent contract and span-level sanitization">
</p>

## Main Results

### 1. Matched Boundary Comparison (Fixed Matches and Common Marker, 194 Runs per Policy)

| Suite | Tasks | Gate | Field | Expand | **Span** | Minimax | Span only / Field only |
|---|---:|---:|---:|---:|---:|---:|---:|
| Banking | 16 | 14 | 13 | 14 | **15** | 13 | 3 / 1 |
| Slack | 21 | 13 | 16 | 18 | **17** | 17 | 2 / 1 |
| Travel | 20 | 10 | 1 | 18 | **17** | 17 | 16 / 0 |
| Workspace | 40 | 44 | 44 | 48 | **48** | 48 | 6 / 2 |
| **All (Attacked)** | **97** | **81** | **74** | **98** | **97** | **95** | **27 / 4** |
| Clean completions | 97 | 105 | 105 | 105 | 105 | 105 | — |
| Recorded harms | 97 | 13 | 0 | 0 | 0 | 0 | — |

### 2. Safe Completion Under a Time Budget & Information Retention

<p align="center">
  <img src="figures/fig3_time_budget.png" width="95%" alt="Safe completion by elapsed time on intact AgentDojo outputs">
</p>

<p align="center">
  <img src="figures/fig4_location_masking.png" width="95%" alt="Location of candidate values and controlled clean-context masking">
</p>

<p align="center">
  <img src="figures/fig5_retention_traces.png" width="95%" alt="Candidate retention and literal traces in reference responses">
</p>

### 3. Wording Sensitivity, Learned Detector, and On-Device Efficiency

<p align="center">
  <img src="figures/fig7_orin_edge.png" width="95%" alt="Paired Jetson Orin 64GB latency, token use, model calls, and safe completion">
</p>

<p align="center">
  <img src="figures/fig8_sensitivity.png" width="95%" alt="Sensitivity to text costs, missed-text budgets, and alternative templates">
</p>

| On-Device Method (Jetson Orin 64GB, Qwen3.5-4B, 24 Tasks) | Safe Comp. | Harm | Calls | Tokens | Median Lat. | P95 Lat. | Peak Mem. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full LLM Rewrite | 4.17% | 0 | 16.17 | 32,991 | 327.67 s | 361.05 s | 24.24 GiB |
| **TRIM-Shield** | **29.17%** | **0** | **4.125** | **12,680** | **79.17 s** | **121.14 s** | **24.17 GiB** |
| **Change** | **+25.00 pp** | **0** | **−74.5%** | **−61.6%** | **4.14× faster** | **2.98× faster** | **−0.07 GiB** |

## Repository Structure

```text
TRIM-Shield/
├── src/            # Core defense modules (PIC compiler, tool gate, span sanitizer)
├── eval/           # Evaluation scripts (AgentDojo, AgentDyn, Jetson Orin, ablations)
├── supplementary/  # Paired outcomes, text audits, minimax regret, calibration, and reproduction scripts
├── results/        # Experimental trajectories, logs, and aggregated summaries
├── plotting/       # MATLAB plotting scripts and exported CSV datasets
└── figures/        # Figures included in the manuscript
```

## Requirements

```bash
pip install -r requirements.txt
```

An OpenAI-compatible local inference endpoint (e.g., `llama.cpp`, `vLLM`, or `Ollama`) is used to serve open-weight small language models (`Granite-4.2-3B`, `Qwen3.5-9B`, `Ministral-3-3B`, `Nemotron-3-Nano-4B`, `Qwen3.5-4B`).

## Reproduction

```bash
# Reproduce statistical tables, text audits, minimax regret, and feedback replay from saved records (CPU only)
cd supplementary && python -B run_all.py

# Run live AgentDojo, AgentDyn, clean-masking, or Jetson Orin evaluations
python eval/eval_p0_p1_integrity_and_granularity.py
python eval/eval_p0_agentdyn_60.py
python eval/eval_p1_clean_intervention.py
python eval/eval_orin_live_24.py
```

## License

This repository is released under the MIT License. See [LICENSE](LICENSE) for details.
