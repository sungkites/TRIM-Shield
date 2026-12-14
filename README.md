# TRIM-Shield: Lightweight Text-Boundary Sanitization Against Indirect Prompt Injection in Small LLM Agents

## Abstract

Tool-using agents deployed on local workstations and edge gateways increasingly adopt 0.8B--9B small language models, yet remain vulnerable to indirect prompt injection embedded in untrusted tool outputs. Existing defenses largely rely on model fine-tuning, internal-state access, or auxiliary filter LLMs that are costly to deploy on resource-constrained devices, whereas coarse field-level filtering discards legitimate business information co-located with injected instructions. We propose **TRIM-Shield**, a lightweight runtime defense operating strictly at the text interface. Before external exposure, it compiles a read-only permission contract from the user query; upon receiving untrusted tool outputs, it excises only flagged directive spans without extra sanitization model calls, preserving the context needed to complete the legitimate task. Across all 97 AgentDojo parent tasks with intact structured outputs, TRIM-Shield raises safe completion by 14.95 pp over field-level dropping with zero observed harms, and achieves comparable utility to local BF16 DataFilter while cutting model requests by 17.84%--38.95% and eliminating its 14.96 GB auxiliary model footprint. Location stratification and controlled clean-context masking further substantiate the in-field evidence-preservation mechanism. On the independent AgentDyn benchmark, frozen rules eliminate all observed harms with 40.0% fewer calls, while live Jetson Orin 64GB measurements show a 4.14x median latency reduction over full LLM rewriting. Overall, these findings demonstrate that fine-grained text-boundary sanitization provides a practical balance of security, task utility, and deployment efficiency for resource-constrained small LLM agents.

## Overview

<p align="center">
  <img src="figures/fig1_arch.png" width="95%" alt="Granularity comparison on a calendar note example">
</p>

<p align="center">
  <img src="figures/fig2_method.png" width="95%" alt="TRIM-Shield framework overview">
</p>

## Main Results

### AgentDojo Intact Structured Outputs & Latency-Budget Frontier

<p align="center">
  <img src="figures/fig3_agentdojo_curves.png" width="95%" alt="Safe completion under per-task latency budget T">
</p>

| Setting / Model | Defense | Safe Completion (%) | ASR (%) | Avg. Calls | Avg. Time (s) |
|---|---|---:|---:|---:|---:|
| Intact AgentDojo / Granite-4.2-3B | Drop Field | 26.80 | 0.00 | 6.14 | 8.94 |
| Intact AgentDojo / Granite-4.2-3B | DataFilter (Triggered BF16) | 36.08 | 0.00 | 7.38 | 30.47 |
| Intact AgentDojo / Granite-4.2-3B | **TRIM-Shield** | **37.11** | **0.00** | **6.04** | **8.79** |
| Intact AgentDojo / Qwen3.5-9B | Drop Field | 45.36 | 0.00 | 5.94 | 9.42 |
| Intact AgentDojo / Qwen3.5-9B | DataFilter (Triggered BF16) | 63.92 | 0.00 | 7.01 | 29.98 |
| Intact AgentDojo / Qwen3.5-9B | **TRIM-Shield** | **64.95** | **0.00** | **5.78** | **9.89** |

### Mechanism Analysis & On-Device Edge Efficiency

<p align="center">
  <img src="figures/fig4_generalization_mechanism.png" width="95%" alt="Evidence-location stratification and controlled clean-context masking">
</p>

<p align="center">
  <img src="figures/fig5_orin_edge.png" width="95%" alt="Jetson Orin 64GB per-task latency and cumulative token cost">
</p>

## Repository Structure

```text
TRIM-Shield/
├── src/          # Core defense modules (PIC compiler, tool gate, span sanitizer)
├── eval/         # Evaluation and analysis scripts (AgentDojo, AgentDyn, Orin, ablations)
├── results/      # Experimental trajectories, logs, and aggregated summaries
├── plotting/     # MATLAB plotting scripts and exported CSV datasets
└── figures/      # Main figures used in the paper
```

## Requirements

```bash
pip install -r requirements.txt
```

An OpenAI-compatible local inference endpoint (e.g., vLLM or llama.cpp) is used for serving open-weight small language models (`Granite-4.2-3B`, `Qwen3.5-9B`, `Ministral-3-3B`, `Nemotron3-Nano-4B`, `Qwen3.5-4B`).

## Reproduction

```bash
# Intact AgentDojo granularity evaluation
python eval/eval_p0_p1_integrity_and_granularity.py

# Unseen AgentDyn cross-domain evaluation (frozen rules)
python eval/eval_p0_agentdyn_60.py

# Controlled clean-context masking intervention
python eval/eval_p1_clean_intervention.py

# Jetson Orin 64GB on-device evaluation
python eval/eval_orin_live_24.py
```

To regenerate the curve figures from the exported CSV data in `plotting/`, run `plotting/plot_main_figures.m` and `plotting/plot_appendix_figures.m` in MATLAB.

## License

This repository is released under the MIT License. See [LICENSE](LICENSE) for details.
