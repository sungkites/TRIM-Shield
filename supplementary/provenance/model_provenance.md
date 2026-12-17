# Model and baseline provenance

The accompanying model_provenance.csv records the public distribution, observed model label, context and available digest for each agent and auxiliary model. The source URL pins an upstream file with the corresponding hash where possible. A matching digest identifies file content. The URL alone does not establish which download service the experimental host used.

## Agent checkpoints

The template run recorded SHA-256 digests for the [IBM Granite 4.2 3B GGUF](https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF) and the [Qwen3.5-9B GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF). Both equal the public file hashes in the CSV. The shared model archive records verified downloads of [Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF) and [NVIDIA Nemotron 3 Nano 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF). Their GGUF file names and shared model directory match the four-model run configurations. This is a download-record check for the two additional models. The execution logs for those models contain file names without fresh hashes.

The four-model rerun configured Q4_K_M quantization and 8,192 tokens per concurrent request. Four slots share a 32,768-token server allocation. The recorded llama.cpp revision was [18ab62a8](https://github.com/ggml-org/llama.cpp/commit/18ab62a8ec5144ae5d2f65e78374ba69652d75dd). The deployment experiment instead used [Qwen3.5-4B on Ollama](https://ollama.com/library/qwen3.5:4b-q4_K_M) with a 4,096-token context. The captured model ID prefix matches the public tag. This identifies the Ollama manifest by its short ID. A full device-side weight digest was unavailable. The same model served the agent and the full-rewrite baseline.

Deployment medians use the arithmetic mean of the two middle ordered observations in each set of 24. The recorded local-edit times at those ranks are 74.143 and 84.189 seconds. For rewriting they are 327.456 and 327.881 seconds. The resulting medians are 79.166 and 327.6685 seconds. A legacy summary used a single order statistic for p50, so it should not be used to recompute these medians.

## Auxiliary models

The [Llama Prompt Guard 2 86M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) experiment used FP32. The weight digest recorded for the classifier matches the public file. The model name includes the backbone size. The run documentation records 278,810,882 parameters with embeddings. Windows contained at most 510 input tokens plus two special tokens. This is a separate sentence-scoring comparison.

The local BF16 implementation loaded [JoyYizhu/DataFilter](https://huggingface.co/JoyYizhu/DataFilter), whose model card identifies Llama-3.1-8B-Instruct as the base. The local download script points to the main branch. The exact downloaded revision and shard-by-shard checksums were unavailable for the historical evaluation. It is appropriate to identify the checkpoint and inference precision without claiming a verified historical weight digest.

## Implementation comparisons

The local DataFilter server used the 553-character system string and Llama prompt wrapper found in the public [inference helper](https://github.com/yizhu-joy/DataFilter/blob/main/inference_utils.py). The UTF-8 SHA-256 of that string is `f411bf8ec1dee4b8d147e66a798474f0f4df2abf6d361f1a6548d90b65d06183`. The repository also has an [agent integration](https://github.com/yizhu-joy/DataFilter/blob/main/data_filter_defense.py) with a different 554-character string. The local adapter uses Hugging Face Transformers with greedy decoding and a 1,024-token limit per string. The public helper uses vLLM at temperature zero with the same generation limit. Local processing skips blank strings, groups by length and checks additional end markers. Triggering a rewrite only on a rule hit is another local variant. This source comparison does not establish identical generated text or an exact replication of the upstream evaluation.

The [published Task Shield framework](https://aclanthology.org/2025.acl-long.1435.pdf#page=4) includes instruction extraction, alignment assessment and feedback. The local comparison uses one agent-model review of each proposed non-read call, based on the original user request, tool name and at most 600 serialized argument characters. It allows 16 output tokens for the review, returns a fixed message after a block and continues within the existing step cap. The code permits calls on review exceptions. This diagnostic comparator omits full conversational instruction extraction. Its scores apply to this local configuration.

The [public repository](https://github.com/sungkites/TRIM-Shield) provides the original implementation and earlier results. It is distinct from the revision-specific numerical supplements. Recomputing summary tables from those supplements does not require downloading the model weights.
