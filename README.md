# DegBENCH

A model-agnostic benchmarking framework for measuring **Degradation Points** in LLM tool-calling under increasing tool load and semantic distractor pressure.

---

## Overview

DegBENCH answers a practical question: *at what point does a given language model break down when choosing from a growing set of tools?*

The framework runs a model against a fixed target use case while incrementally adding distractor tools to the context. It measures accuracy at each step and identifies the exact tool count at which performance drops below a defined threshold and stays there. This threshold crossing is called the **Degradation Point (DP)**.

DegBENCH is **model-agnostic** and **domain-agnostic**. It works with any model that exposes an OpenAI-compatible function-calling API, whether served locally via vLLM, Ollama, or any cloud provider. The target use case, the distractor pool, and the hard negatives are all fully replaceable. The methodology and the detection algorithm remain unchanged regardless of model or domain.

The framework was developed as part of a master's thesis investigating tool-calling robustness in open-source language models. The full results for Qwen3-1.7B, Qwen3-8B, and Qwen3-32B from that study are included under `results/` and can be queried and visualised without running the benchmark again.

---

## Who Is This For?

**Organizations evaluating open-source models for agentic deployments.**

If your system exposes a set of tools to an LLM and you need to decide which model to use, DegBENCH gives you a structured, reproducible answer for your specific use case. You define your own target tool, your own semantically similar alternatives (hard negatives), and optionally your own distractor pool. You then run the benchmark across candidate models and compare where each one degrades.

Concrete scenarios this framework addresses:

- You have an agent with access to 30+ tools and want to know whether a 7B model is sufficient or whether you need a 32B model for reliable selection.
- You want to quantify how much semantically similar tools (e.g. two tools that both "generate content" for different channels) hurt accuracy compared to unrelated distractors.
- You want a reproducible, documented methodology to justify a model-sizing decision to stakeholders.
- You want to stress-test a new model family against your production use case before deployment.

The framework is designed to be forked and adapted. Replace the target tool, the distractors, and the model endpoint and run it on your own scenario.

---

## Methodology

### What Is a Degradation Point?

A Degradation Point is the minimum number of tools $t$ at which a model's accuracy drops below a threshold and remains below it for a confirmation window of $k$ subsequent steps. The confirmation window rules out stochastic one-off failures.

Formally:

$$
\text{DP} = \min \left\{ t \in \mathbb{N} \;\middle|\; \text{Acc}(t) < \tau \;\land\; \forall\, i \in \{1, \ldots, k\} : \text{Acc}(t + i) < \tau \right\}
$$

Where:

$$
\tau = \alpha \cdot \text{Acc}_{\text{baseline}}
$$

- $\text{Acc}(t)$: accuracy at tool count $t$, measured as the fraction of correct calls over $R$ repetitions at that step.
- $\text{Acc}_{\text{baseline}}$: accuracy when only the target tool is present (no distractors). Measured per model at the start of each run.
- $\alpha = 0.9$: threshold factor. The DP triggers when accuracy falls below 90% of the model's own baseline.
- $k = 5$: confirmation window. All five subsequent steps must also be below $\tau$ to confirm the DP.
- $R = 10$: repetitions per step. Each tool-count step is evaluated ten times to account for the stochastic nature of LLM outputs.

### Round Design: Random Negatives and Hard Negatives

DegBENCH structures experiments in **rounds**. Each round adds one additional **Hard Negative (HN)** to the fixed distractor set and re-runs the full incremental sequence.

| Round | Hard Negatives in context | Random Negatives added |
|-------|--------------------------|------------------------|
| 0     | 0                        | 1 → N (incremental)    |
| 1     | 1                        | 1 → N (incremental)    |
| 2     | 2                        | 1 → N (incremental)    |
| ...   | ...                      | ...                    |
| 5     | 5                        | 1 → N (incremental)    |

**Random Negative Distractors** are semantically unrelated tools drawn at random from a large pool. They test degradation under pure context load.

**Hard Negative Distractors** are semantically similar tools that share vocabulary, structure, or intent with the target tool. They are manually constructed per use case and validated via cosine similarity in the embedding space of the target model family. Comparing Round 0 against Rounds 1 through 5 at the same total tool count isolates the effect of semantic similarity on accuracy.

### HN Saturation

If a model's accuracy is already below $\tau$ at the very first measurable step of a round (i.e. with only the target tool plus all HNs present, before any random distractors are added), that round is classified as `hn_saturated`. No DP is defined for that round because the degradation is caused by the HN composition alone, not by tool quantity. The benchmark terminates the round immediately and records the saturation accuracy.

### Error Taxonomy

Each API call is classified into one of the following error types:

| Error Type | Description |
|---|---|
| `correct` | Correct tool selected with correct arguments |
| `wrong_tool` | Wrong tool selected (not a hard negative) |
| `wrong_tool_hard_negative` | Wrong tool selected and it is a hard negative |
| `wrong_params` | Correct tool selected but arguments are wrong |
| `missing_params` | Correct tool selected but required arguments are missing |
| `no_tool_call` | Model produced no tool call at all |
| `parse_error` | Model output could not be parsed as a valid tool call |
| `context_overflow` | Tool list exceeded the model's context window |

---

## Repository Structure

```
DegBENCH/
├── benchmark_config.json                                    # Central configuration for a benchmark run
├── degradation_forward_method.py                            # Core benchmark runner (DP detection algorithm)
├── analyze_results.py                                       # Plot and report generation from result JSONs
├── analyze_tool_embeddings.py                               # Hard negative validation via embedding similarity
├── degbench_cli.py                                          # CLI for querying result JSONs interactively
├── hard_negatives_distractors.json                          # Hard negatives for the configured target tool
├── unique_tools_3605.json                                   # Full random distractor pool (3605 tools, xlam-60k)
├── unique_tools_cleaned_generate_social_media_post.json     # Pool cleaned for the current target tool
├── results/                                                 # Raw result JSONs from benchmark runs
│   ├── degbench_Qwen_Qwen3-1.7B_*.json                     # Qwen3-1.7B results (master's thesis)
│   ├── degbench_Qwen_Qwen3-8B_*.json                       # Qwen3-8B results (master's thesis)
│   └── degbench_Qwen_Qwen3-32B_*.json                      # Qwen3-32B results (master's thesis)
└── analysis_output/                                         # Generated plots and text reports
```

---

## Quickstart

### Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- A running model server with an OpenAI-compatible function-calling API

### Installation

```bash
git clone https://github.com/your-org/DegBENCH.git
cd DegBENCH
uv sync
```

Or with pip:

```bash
pip install openai matplotlib numpy
```

### Run the Benchmark

1. Configure `benchmark_config.json` (see Configuration Reference below)
2. Start your model server (e.g. vLLM, Ollama, or any OpenAI-compatible endpoint)
3. Run:

```bash
uv run degradation_forward_method.py --config benchmark_config.json --model Qwen/Qwen3-8B
```

The result JSON is written to `results/`. The `--model` flag overrides the model field in the config.

---

## Configuration Reference

All benchmark parameters live in `benchmark_config.json`. This file is the single source of truth for a run.

### Target Tool

```json
"target_tool": { ... }
```

The tool the model is supposed to select in every call. Defined as a standard JSON Schema function object (name, description, parameters).

### Target Query and Expected Parameters

```json
"target_query": "...",
"expected_parameters": { ... }
```

The user query the model receives. `expected_parameters` defines what a correct call looks like and is used for accuracy evaluation.

### Files

```json
"files": {
  "random_distractors": "unique_tools_cleaned_generate_social_media_post.json",
  "hard_negatives": "hard_negatives_distractors.json"
}
```

Paths to the distractor pool and the hard negatives file. Both are replaceable.

### Benchmark Parameters

| Field | Default | Description |
|---|---|---|
| `model` | `Qwen/Qwen3-1.7B` | Model identifier passed to the API |
| `system_prompt` | see config | System message prepended to every call |
| `repetitions_per_step` | `10` | Repetitions per tool-count step ($R$) |
| `tools_increment` | `1` | Tools added per step |
| `forward_check_count` | `5` | Confirmation window size ($k$) |
| `alpha` | `0.9` | Threshold factor ($\alpha$) |
| `num_hard_negative_rounds` | `6` | Total rounds (0 = no HN, 1–5 = 1–5 HNs) |
| `inference_base_url` | `http://localhost:8010/v1/` | OpenAI-compatible API endpoint |
| `api_key` | `EMPTY` | API key (use `EMPTY` for local servers) |

### Inference Parameters

```json
"inference": {
  "temperature": 0.7,
  "top_p": 0.8,
  "top_k": 20,
  "min_p": 0.0,
  "seed": null,
  "max_tokens": null,
  "enable_thinking": false
}
```

`top_k`, `min_p`, and `enable_thinking` are model-specific fields passed via `extra_body`. Set to `null` for models that do not support them.

---

## Running DegBENCH on Your Own Use Case

### Step 1: Define Your Target Tool

Edit `benchmark_config.json`. Replace `target_tool`, `target_query`, and `expected_parameters` with your use case:

```json
"target_tool": {
  "name": "your_tool_name",
  "description": "What your tool does.",
  "parameters": {
    "type": "object",
    "properties": {
      "param_a": { "type": "string", "description": "..." }
    },
    "required": ["param_a"]
  }
},
"target_query": "A realistic user query that should trigger your tool.",
"expected_parameters": {
  "param_a": "expected value"
}
```

### Step 2: Build and Validate Hard Negatives

Hard negatives are tools that are semantically close to your target (similar description, similar parameters, overlapping intent) but distinct tools that should not be selected for the target query. Construct them manually based on your domain and save them to `hard_negatives_distractors.json` using the same format as the tool pool:

```json
[
  {
    "name": "similar_tool",
    "description": "A tool that sounds like your target but serves a different purpose.",
    "parameters": { ... }
  }
]
```

Validate your hard negatives using the embedding validation script. It computes cosine similarity between your target and each HN and checks that all HNs are closer to the target than the closest random distractor:

```bash
uv run analyze_tool_embeddings.py \
  --config benchmark_config.json \
  --embedding-url http://localhost:8011/v1
```

The script produces a validation report and writes a cleaned distractor pool (`unique_tools_cleaned_<target>.json`) that removes any random tools that are accidentally close to the target. Update `files.random_distractors` in the config to point to this cleaned file.

### Step 3: Optionally Replace the Tool Pool

The default pool (`unique_tools_3605.json`) contains 3605 tools extracted from the Salesforce xlam-function-calling-60k dataset. To use your own pool, provide a JSON file in the same format (a list of tool objects with `name`, `description`, and `parameters`) and update the config:

```json
"files": {
  "random_distractors": "your_tool_pool.json",
  "hard_negatives": "hard_negatives_distractors.json"
}
```

### Step 4: Set Your Model Endpoint

Point `inference_base_url` at your server and set `model` to the identifier your server expects:

```json
"benchmark": {
  "model": "meta-llama/Llama-3.1-8B-Instruct",
  "inference_base_url": "http://localhost:8000/v1/",
  "api_key": "EMPTY"
}
```

Any server that implements the OpenAI Chat Completions API with function-calling support works: vLLM, Ollama, LM Studio, or a cloud provider endpoint.

### Step 5: Run and Compare Models

Run the benchmark once per candidate model by overriding `--model`:

```bash
uv run degradation_forward_method.py --config benchmark_config.json --model meta-llama/Llama-3.1-8B-Instruct
uv run degradation_forward_method.py --config benchmark_config.json --model meta-llama/Llama-3.1-70B-Instruct
```

Both result JSONs land in `results/`. Use the CLI or `analyze_results.py` to compare degradation points across models.

---

## Analyzing Results

### CLI

`degbench_cli.py` provides interactive queries over all result JSONs in `results/` without re-running the benchmark.

```bash
# Summary of all runs
uv run degbench_cli.py overview

# Degradation points for all models and rounds, with comparison
uv run degbench_cli.py dp --compare

# Accuracy curve for a specific model and round
uv run degbench_cli.py accuracy --model 8B --round 0

# Error distribution filtered by type
uv run degbench_cli.py errors --type wrong_tool_hard_negative

# Cross-model comparison at a fixed tool count
uv run degbench_cli.py compare --at-tools 20 --metric errors

# Hard negative confusion matrix
uv run degbench_cli.py confusion

# Individual call traces (errors only)
uv run degbench_cli.py inspect --model 1.7B --round 3 --tools 10 --only-errors

# Export degradation points as CSV
uv run degbench_cli.py export --what dp --format csv
```

### Plots

Generate all plots and a text report from the result JSONs:

```bash
uv run analyze_results.py
```

Plots are written to `analysis_output/`:

| File | Content |
|---|---|
| `accuracy_curves_<model>.png` | Per-model accuracy curves across all rounds |
| `degradation_points_comparison.png` | DP comparison across models and rounds |
| `dp_confirmation_<model>.png` | DP confirmation window detail per model |
| `error_distribution_<model>_round<r>.png` | Error type breakdown per model and round |
| `model_comparison_<n>hn.png` | Cross-model accuracy overlay at fixed HN count |
| `analysis_report.txt` | Full text report with DP table and error summary |

---

## Included Results (Master's Thesis)

The `results/` directory contains the complete raw result JSONs from the master's thesis study. Three models from the Qwen3 family were benchmarked against the `generate_social_media_post` use case with 5 hard negatives and a pool of 3605 random distractors:

| File | Model | Parameters |
|---|---|---|
| `degbench_Qwen_Qwen3-1.7B_*.json` | Qwen3-1.7B | 1.7 billion |
| `degbench_Qwen_Qwen3-8B_*.json` | Qwen3-8B | 8 billion |
| `degbench_Qwen_Qwen3-32B_*.json` | Qwen3-32B | 32 billion |

All plots and reports generated from these runs are available under `analysis_output/`. You can query and visualise the results immediately using the CLI or `analyze_results.py` without re-running the benchmark.

The included results serve as a reference implementation. They demonstrate the framework on a concrete social media content generation use case and illustrate how degradation points shift with model scale and hard negative pressure.
