#!/usr/bin/env python3
"""
Tool Embedding Analysis Script

Analyzes semantic similarity between target tool, hard negatives, and random
distractors using embeddings to validate that hard negatives are closer to the
target than random tools.

Embedding Input: serialized tool schema (name + description + parameters), i.e.
the same representation the evaluated LLM actually sees during function calling.
This avoids the systematic underestimation that name-only embeddings produce for
hard negatives, which are designed to be close on description and parameter
level.

Validation Criteria (both must hold):
  (1) Separation (hard):    min(sim(Target, HN)) > max(sim(Target, RN))
  (2) Absolute nearness:    min(sim(Target, HN)) >= ABSOLUTE_THRESHOLD (0.8)

Tools from the random pool with sim(Target, RN) >= ABSOLUTE_THRESHOLD are, by
definition of a random distractor (semantic dissimilarity to the target), not
random distractors. They are written out into a target-specific cleaned pool
file that the benchmark run uses as its effective random-distractor pool.

Expects a vLLM server running in embedding mode (served with
`--runner pooling`) at the configured --base-url. The default model is
Qwen/Qwen3-Embedding-8B, same family as the evaluated LLMs so the
similarity is measured in the same representation regime.
"""

import json
import argparse
import re
import numpy as np
from datetime import datetime
from openai import OpenAI


ABSOLUTE_THRESHOLD_DEFAULT = 0.8


def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors"""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)


def serialize_tool_schema(tool):
    """Serialize a tool definition to the representation embedded for similarity.

    The serialization mirrors the information the evaluated LLM receives in the
    function-calling prompt: tool name, description, and parameter schema
    (parameter name, type, description, required flag). This is the input on
    which the model actually discriminates between tools, so measuring semantic
    nearness in this representation is the methodologically correct choice.
    """
    name = tool.get('name', '')
    description = tool.get('description', '')
    params = tool.get('parameters', {}) or {}
    properties = params.get('properties', {}) or {}
    required = set(params.get('required', []) or [])

    lines = [f"Tool: {name}", f"Description: {description}"]
    if properties:
        lines.append("Parameters:")
        for pname, pspec in properties.items():
            ptype = pspec.get('type', 'unknown') if isinstance(pspec, dict) else 'unknown'
            pdesc = pspec.get('description', '') if isinstance(pspec, dict) else ''
            req = 'required' if pname in required else 'optional'
            lines.append(f"- {pname} ({ptype}, {req}): {pdesc}")
    else:
        lines.append("Parameters: none")
    return "\n".join(lines)


def safe_slug(text):
    """Make a filename-safe slug from an arbitrary string."""
    slug = re.sub(r'[^A-Za-z0-9_-]+', '_', text.strip())
    return slug.strip('_') or 'target'


def get_embedding(client, model, text):
    """Get embedding for a text using the OpenAI-compatible vLLM embedding API"""
    try:
        response = client.embeddings.create(
            model=model,
            input=text
        )
        return np.array(response.data[0].embedding)
    except Exception as e:
        print(f"Error getting embedding (first 80 chars: {text[:80]!r}): {e}")
        return None


def load_tools():
    """Load all tool definitions"""
    with open('benchmark_config.json', 'r') as f:
        config = json.load(f)
        target_tool = config['target_tool']

    with open('hard_negatives_distractors.json', 'r') as f:
        hard_negatives = json.load(f)

    with open('unique_tools_3605.json', 'r') as f:
        random_distractors = json.load(f)

    return target_tool, hard_negatives, random_distractors


def main():
    parser = argparse.ArgumentParser(
        description='Validate hard negatives via schema-based embedding similarity',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default settings (expects vLLM embedding server on :8011)
  python analyze_tool_embeddings.py

  # Point at a different embedding endpoint
  python analyze_tool_embeddings.py --base-url http://localhost:9000/v1/

  # Use a different embedding model
  python analyze_tool_embeddings.py --embedding-model Qwen/Qwen3-Embedding-4B

  # Override the absolute similarity threshold (default: 0.8)
  python analyze_tool_embeddings.py --threshold 0.75
        """
    )

    parser.add_argument(
        '--embedding-model', '-m',
        type=str,
        default='Qwen/Qwen3-Embedding-8B',
        help='Embedding model to use (default: Qwen/Qwen3-Embedding-8B, '
             'served by vLLM in embedding mode)'
    )

    parser.add_argument(
        '--base-url', '-u',
        type=str,
        default='http://localhost:8011/v1/',
        help='OpenAI-compatible base URL of the embedding server. '
             'Default: http://localhost:8011/v1/ (separate vLLM instance '
             'for embeddings, distinct port from the inference server on 8010).'
    )

    parser.add_argument(
        '--api-key', '-k',
        type=str,
        default='EMPTY',
        help='API key (vLLM accepts any non-empty string by default).'
    )

    parser.add_argument(
        '--threshold', '-t',
        type=float,
        default=ABSOLUTE_THRESHOLD_DEFAULT,
        help=f'Absolute cosine-similarity threshold (default: {ABSOLUTE_THRESHOLD_DEFAULT}). '
             'Every HN must reach this value; every random tool at or above this '
             'value is removed from the random pool into a target-specific cleaned pool.'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='embedding_analysis_report.txt',
        help='Output report file (default: embedding_analysis_report.txt)'
    )

    args = parser.parse_args()

    print("=" * 80)
    print("TOOL EMBEDDING ANALYSIS (serialized-schema mode)")
    print("=" * 80)
    print(f"Embedding Model:     {args.embedding_model}")
    print(f"Absolute Threshold:  {args.threshold}")
    print(f"Output File:         {args.output}")
    print("=" * 80)
    print()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    print("Loading tools...")
    target_tool, hard_negatives, random_distractors = load_tools()

    target_name = target_tool['name']
    target_text = serialize_tool_schema(target_tool)

    print(f"[OK] Target Tool:       {target_name}")
    print(f"[OK] Hard Negatives:    {len(hard_negatives)}")
    print(f"[OK] Random Distractors: {len(random_distractors)}")
    print()

    print("Generating embeddings (schema-serialized)...")
    print("  [1/3] Target tool embedding...")
    target_embedding = get_embedding(client, args.embedding_model, target_text)
    if target_embedding is None:
        print("[FAIL] Failed to generate target embedding.")
        return

    print(f"  [2/3] Hard negative embeddings ({len(hard_negatives)} tools)...")
    hn_embeddings = {}
    for i, tool in enumerate(hard_negatives, 1):
        name = tool['name']
        print(f"    {i}/{len(hard_negatives)}: {name}")
        emb = get_embedding(client, args.embedding_model, serialize_tool_schema(tool))
        if emb is not None:
            hn_embeddings[name] = emb

    print(f"  [3/3] Random distractor embeddings ({len(random_distractors)} tools)...")
    rn_embeddings = {}
    for i, tool in enumerate(random_distractors, 1):
        if i % 200 == 0:
            print(f"    Progress: {i}/{len(random_distractors)}")
        name = tool['name']
        emb = get_embedding(client, args.embedding_model, serialize_tool_schema(tool))
        if emb is not None:
            rn_embeddings[name] = emb

    print(f"[OK] Hard-negative embeddings:  {len(hn_embeddings)}")
    print(f"[OK] Random-pool embeddings:    {len(rn_embeddings)}")
    print()

    print("Calculating similarities...")
    hn_similarities = {n: cosine_similarity(target_embedding, e)
                       for n, e in hn_embeddings.items()}
    rn_similarities = {n: cosine_similarity(target_embedding, e)
                       for n, e in rn_embeddings.items()}
    print("[OK] Similarities calculated.")
    print()

    # Aggregates
    rn_values = np.array(list(rn_similarities.values()))
    hn_values = np.array(list(hn_similarities.values()))
    rn_mean, rn_std = float(rn_values.mean()), float(rn_values.std())
    rn_min, rn_max = float(rn_values.min()), float(rn_values.max())
    hn_mean = float(hn_values.mean())
    hn_min, hn_max = float(hn_values.min()), float(hn_values.max())

    rn_sorted = sorted(rn_similarities.items(), key=lambda x: x[1], reverse=True)
    hn_sorted = sorted(hn_similarities.items(), key=lambda x: x[1], reverse=True)
    top_10_rn = rn_sorted[:10]

    # Validation criteria
    criterion_separation = hn_min > rn_max
    criterion_absolute = hn_min >= args.threshold
    hn_below_threshold = [n for n, s in hn_similarities.items() if s < args.threshold]
    rn_above_threshold = [(n, s) for n, s in rn_similarities.items() if s >= args.threshold]
    overall_pass = criterion_separation and criterion_absolute

    # Cleaned pool: keep only random tools strictly below threshold
    cleaned_tools = []
    removed_tools = []
    for tool in random_distractors:
        tname = tool['name']
        sim = rn_similarities.get(tname)
        if sim is None:
            # Embedding failed — conservatively keep the tool.
            cleaned_tools.append(tool)
            continue
        if sim < args.threshold:
            cleaned_tools.append(tool)
        else:
            removed_tools.append((tname, float(sim)))

    target_slug = safe_slug(target_name)
    cleaned_filename = f"unique_tools_cleaned_{target_slug}.json"
    with open(cleaned_filename, 'w') as f:
        json.dump(cleaned_tools, f, indent=2)

    # Report
    print(f"Writing report to {args.output}...")
    with open(args.output, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("TOOL EMBEDDING ANALYSIS REPORT (schema-serialized)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Generated:          {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Embedding Model:    {args.embedding_model}\n")
        f.write(f"Absolute Threshold: {args.threshold}\n")
        f.write("=" * 80 + "\n\n")

        f.write("TARGET TOOL\n")
        f.write("-" * 80 + "\n")
        f.write(f"Name: {target_name}\n")
        f.write(f"Description: {target_tool.get('description', '')}\n\n")

        f.write("=" * 80 + "\n")
        f.write("1. RANDOM-POOL SIMILARITY STATISTICS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Pool size (embedded): {len(rn_similarities)} (of {len(random_distractors)})\n")
        f.write(f"Mean similarity:      {rn_mean:.4f}\n")
        f.write(f"Std deviation:        {rn_std:.4f}\n")
        f.write(f"Min similarity:       {rn_min:.4f}\n")
        f.write(f"Max similarity:       {rn_max:.4f}\n\n")
        f.write("Top 10 closest random tools:\n")
        f.write("-" * 80 + "\n")
        for i, (n, s) in enumerate(top_10_rn, 1):
            f.write(f"{i:2d}. {n:60s} | Similarity: {s:.4f}\n")
        f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("2. HARD-NEGATIVE SIMILARITIES\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Count:                {len(hn_similarities)}\n")
        f.write(f"Mean similarity:      {hn_mean:.4f}\n")
        f.write(f"Min similarity:       {hn_min:.4f}\n")
        f.write(f"Max similarity:       {hn_max:.4f}\n")
        f.write(f"HNs below threshold:  {len(hn_below_threshold)} / {len(hn_similarities)} "
                f"(threshold = {args.threshold})\n\n")
        f.write("Individual Hard Negatives (sorted by similarity):\n")
        f.write("-" * 80 + "\n")
        for i, (n, s) in enumerate(hn_sorted, 1):
            status = "[PASS]" if s >= args.threshold else "[FAIL]"
            f.write(f"{status} {i}. {n:60s} | Similarity: {s:.4f}\n")
        f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("3. VALIDATION CRITERIA\n")
        f.write("=" * 80 + "\n\n")
        f.write("Criterion (1) — Separation: min(HN) > max(RN)\n")
        f.write(f"  min(HN) = {hn_min:.4f}\n")
        f.write(f"  max(RN) = {rn_max:.4f}\n")
        f.write(f"  Result: {'PASS' if criterion_separation else 'FAIL'}\n\n")
        f.write(f"Criterion (2) — Absolute nearness: min(HN) >= {args.threshold}\n")
        f.write(f"  min(HN) = {hn_min:.4f}\n")
        f.write(f"  Result: {'PASS' if criterion_absolute else 'FAIL'}\n")
        f.write(f"  Hard negatives below threshold: {len(hn_below_threshold)} "
                f"/ {len(hn_similarities)}\n")
        if hn_below_threshold:
            below_sorted = sorted(
                ((n, hn_similarities[n]) for n in hn_below_threshold),
                key=lambda x: x[1]
            )
            for n, s in below_sorted:
                delta = args.threshold - s
                f.write(f"    - {n:60s} | Similarity: {s:.4f} "
                        f"(delta to threshold: -{delta:.4f})\n")
        f.write("\n")

        f.write(f"OVERALL VALIDATION: {'PASS' if overall_pass else 'FAIL'}\n\n")

        f.write("=" * 80 + "\n")
        f.write("4. CLEANED RANDOM POOL\n")
        f.write("=" * 80 + "\n\n")
        f.write("A random distractor is, by definition, a tool semantically dissimilar\n")
        f.write("to the target. Any random-pool tool whose similarity to the target\n")
        f.write(f"is >= {args.threshold} does not satisfy this definition and is\n")
        f.write("removed from the effective random-distractor pool.\n\n")
        f.write(f"Original pool size:  {len(random_distractors)}\n")
        f.write(f"Tools removed:       {len(removed_tools)}\n")
        f.write(f"Effective pool size: {len(cleaned_tools)}\n")
        f.write(f"Output file:         {cleaned_filename}\n\n")
        if removed_tools:
            f.write("Removed tools (sorted by similarity, descending):\n")
            f.write("-" * 80 + "\n")
            for n, s in sorted(removed_tools, key=lambda x: x[1], reverse=True):
                f.write(f"  {n:60s} | Similarity: {s:.4f}\n")
            f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 80 + "\n")
        f.write(f"HN mean similarity:        {hn_mean:.4f}\n")
        f.write(f"RN mean similarity:        {rn_mean:.4f}\n")
        f.write(f"Delta (HN mean - RN mean): {hn_mean - rn_mean:.4f}\n")
        f.write(f"Separation holds:          {criterion_separation}\n")
        f.write(f"Absolute threshold holds:  {criterion_absolute}\n")
        f.write(f"HNs below threshold:       {len(hn_below_threshold)} "
                f"/ {len(hn_similarities)}\n")
        f.write(f"Effective pool size:       {len(cleaned_tools)}\n")
        f.write("=" * 80 + "\n")

    print(f"[OK] Report saved to {args.output}")
    print(f"[OK] Cleaned pool saved to {cleaned_filename}")
    print()

    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"min(HN) = {hn_min:.4f}   max(RN) = {rn_max:.4f}")
    print(f"Criterion (1) Separation       min(HN) > max(RN):  "
          f"{'PASS' if criterion_separation else 'FAIL'}")
    print(f"Criterion (2) Absolute nearness min(HN) >= {args.threshold}: "
          f"{'PASS' if criterion_absolute else 'FAIL'}")
    print(f"HNs below threshold: {len(hn_below_threshold)} / {len(hn_similarities)}")
    if hn_below_threshold:
        for n in sorted(hn_below_threshold, key=lambda x: hn_similarities[x]):
            print(f"  - {n}: {hn_similarities[n]:.4f}")
    print(f"Overall Validation: {'PASS' if overall_pass else 'FAIL'}")
    print(f"Removed from random pool: {len(removed_tools)} "
          f"(effective pool size: {len(cleaned_tools)})")
    print("=" * 80)


if __name__ == "__main__":
    main()

# Made with Bob
