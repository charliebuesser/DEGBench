#!/usr/bin/env python3
"""
DegBENCH - Tool Calling Degradation Benchmark
Accuracy-based forward method with formal Degradation Point detection.

Implements the Degradation Point formalization from the master thesis:
  DP = min t such that Acc(t) < tau AND Acc(t+i) < tau for i=1..k
  where tau = alpha * AccuracyBaseline

Inference backend: vLLM (OpenAI-compatible server, default port 8010).
Models are served in full precision (BF16/FP16), no quantization.
Tool calling is parsed natively by vLLM (--enable-auto-tool-choice with
a Qwen-compatible --tool-call-parser such as 'hermes').

Configuration is loaded from benchmark_config.json.
Only --model and --config can be overridden via CLI.
"""

import json
import random
import argparse
import sys
import os
import time
from datetime import datetime

from openai import OpenAI


class Tee:
    """Duplicate writes to stdout/stderr into a log file.

    Ensures the full console trace of a benchmark run (configuration print,
    baseline, per-step progress, forward checks, DP announcements, summary)
    is persisted alongside the results JSON under report_{identifier}.txt.
    """

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)
        self.log_file.flush()

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return getattr(self.stream, 'isatty', lambda: False)()


# Effektive max_model_len, die wir an vLLM durchreichen (siehe §4.6 Methodik
# und hardware_setup/start_llm.sh). Wird nur für die Fortschrittsanzeige
# als Bezugsgröße der Context-Auslastung verwendet. Das tatsächliche Limit
# kommt vom vLLM-Server; bei Überschreitung schlägt der Call fehl und wird
# als error_type="context_overflow" klassifiziert.
MAX_MODEL_LEN = 32768


# ===== CONFIGURATION =====

def load_config(config_path):
    """Load benchmark configuration from JSON file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def load_tools(config):
    """Load random distractor tool pool (full xlam-60k derived pool)."""
    files = config.get('files', {})
    path = files.get('random_distractors', 'unique_tools_3605.json')

    print(f"  Random distractors: {path}")
    with open(path, 'r') as f:
        return json.load(f)


def build_inference_kwargs(config):
    """Build kwargs dict for chat.completions.create from inference config.

    Only non-None values are included, so unset fields fall back to the
    vLLM/OpenAI-client defaults.

    Qwen3-specific options (top_k, min_p, enable_thinking) are not part
    of the OpenAI schema and are routed through ``extra_body``. Qwen3
    exposes a ``chat_template_kwargs.enable_thinking`` flag to toggle
    thinking mode; DegBENCH sets this to False for all runs so the
    measured degradation reflects the non-thinking regime recommended
    in the official Qwen3 model card.
    """
    inf = config.get('benchmark', {}).get('inference', {}) or {}
    kwargs = {}
    for key in ('temperature', 'top_p', 'seed', 'max_tokens'):
        val = inf.get(key)
        if val is not None:
            kwargs[key] = val

    extra_body = {}
    for key in ('top_k', 'min_p'):
        val = inf.get(key)
        if val is not None:
            extra_body[key] = val

    enable_thinking = inf.get('enable_thinking')
    if enable_thinking is not None:
        extra_body['chat_template_kwargs'] = {'enable_thinking': bool(enable_thinking)}

    if extra_body:
        kwargs['extra_body'] = extra_body

    return kwargs


def load_hard_negatives(config):
    """Load hard negative distractor tools and convert to OpenAI format."""
    files = config.get('files', {})
    hn_file = files.get('hard_negatives', 'hard_negatives_distractors.json')

    print(f"  Hard negatives: {hn_file}")
    with open(hn_file, 'r') as f:
        raw = json.load(f)

    hard_negatives = []
    for hn in raw:
        hard_negatives.append({
            "type": "function",
            "function": {
                "name": hn['name'],
                "description": hn['description'],
                "parameters": hn['parameters']
            }
        })
    return hard_negatives


# ===== FORMAT CONVERSION =====

def convert_tool_to_openai_format(tool):
    """Convert a tool from flat JSON format to OpenAI function-calling format."""
    properties = {}
    required = []

    for param_name, param_info in tool['parameters'].items():
        prop = {
            "type": param_info.get('type', 'string')
                .replace('str', 'string')
                .replace('int', 'integer')
                .replace('bool', 'boolean'),
            "description": param_info.get('description', '')
        }
        if 'default' in param_info:
            prop['default'] = param_info['default']
        properties[param_name] = prop

        if 'default' not in param_info:
            required.append(param_name)

    return {
        "type": "function",
        "function": {
            "name": tool['name'],
            "description": tool['description'],
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required
            }
        }
    }


def build_target_tool(config):
    """Build target tool in OpenAI format from config."""
    t = config['target_tool']
    return {
        "type": "function",
        "function": {
            "name": t['name'],
            "description": t['description'],
            "parameters": t['parameters']
        }
    }


# ===== RESPONSE CHECKING =====

def check_response(response, expected_tool_name, expected_params, hard_negative_names):
    """Check response correctness and return structured result.

    Error types:
      correct               - correct tool and all parameters
      wrong_tool             - selected a random distractor
      wrong_tool_hard_negative - selected a hard negative distractor
      wrong_params           - correct tool, wrong parameter values
      missing_params         - correct tool, missing parameters
      no_tool_call           - model did not call any tool
      parse_error            - could not parse arguments JSON
    """
    result = {
        "is_correct": False,
        "error_type": "unknown",
        "error_detail": "",
        "called_tool": None,
        "called_arguments": None
    }

    if not response.choices[0].message.tool_calls:
        result["error_type"] = "no_tool_call"
        result["error_detail"] = "Model did not make a tool call"
        return result

    tool_call = response.choices[0].message.tool_calls[0]
    called_name = tool_call.function.name
    result["called_tool"] = called_name

    # Wrong tool?
    if called_name != expected_tool_name:
        if called_name in hard_negative_names:
            result["error_type"] = "wrong_tool_hard_negative"
        else:
            result["error_type"] = "wrong_tool"
        result["error_detail"] = f"Called '{called_name}' instead of '{expected_tool_name}'"
        return result

    # Parse arguments
    try:
        arguments = json.loads(tool_call.function.arguments)
        result["called_arguments"] = arguments
    except (json.JSONDecodeError, TypeError):
        result["error_type"] = "parse_error"
        result["error_detail"] = "Failed to parse arguments as JSON"
        return result

    # Check individual parameters
    missing = []
    wrong = []

    for key, expected_val in expected_params.items():
        if key not in arguments:
            missing.append(key)
            continue

        actual_val = arguments[key]

        # Type normalization for comparison
        try:
            if isinstance(expected_val, int) and isinstance(actual_val, str):
                actual_val = int(actual_val)
            elif isinstance(expected_val, str) and isinstance(actual_val, int):
                actual_val = str(actual_val)
            elif isinstance(expected_val, bool) and isinstance(actual_val, str):
                actual_val = actual_val.lower() in ('true', '1', 'yes')
        except (ValueError, AttributeError):
            pass

        if isinstance(expected_val, str) and isinstance(actual_val, str):
            if actual_val.lower() != expected_val.lower():
                wrong.append(f"{key}: '{actual_val}' != '{expected_val}'")
        elif actual_val != expected_val:
            wrong.append(f"{key}: {actual_val} != {expected_val}")

    if missing or wrong:
        parts = []
        if missing:
            parts.append(f"Missing: {', '.join(missing)}")
        if wrong:
            parts.append(f"Wrong: {', '.join(wrong)}")
        result["error_type"] = "missing_params" if (missing and not wrong) else "wrong_params"
        result["error_detail"] = "; ".join(parts)
        return result

    result["is_correct"] = True
    result["error_type"] = "correct"
    result["error_detail"] = "Correct tool and parameters"
    return result


# ===== SINGLE API CALL =====

def build_messages(system_prompt, target_query):
    """Build the message list for a chat completion call.

    A minimal, domain-free system prompt fixes the tool-use regime so that
    the measured degradation reflects tool-selection behaviour and not the
    model's fallback into plain-chat mode. The prompt contains no
    information about the target domain, tool count or distractor
    similarity and is therefore orthogonal to the independent variables.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": target_query})
    return messages


def test_single_call(client, model, target_tool, target_query,
                     expected_tool_name, expected_params,
                     hard_negatives, hard_negative_names,
                     tool_pool, n_tools, num_hard_negatives,
                     inference_kwargs, system_prompt):
    """Execute a single API call with n_tools and return structured result."""

    # Build tool list: target + randomly sampled hard negatives + random distractors
    sampled_hns = random.sample(hard_negatives[:], num_hard_negatives) if num_hard_negatives > 0 else []
    special_tools = [target_tool] + sampled_hns
    num_random = max(0, n_tools - len(special_tools))

    if num_random > len(tool_pool):
        num_random = len(tool_pool)

    random_tools = [convert_tool_to_openai_format(t)
                    for t in random.sample(tool_pool, num_random)]

    # Insert special tools at random positions
    tools = random_tools.copy()
    shuffled_special = special_tools.copy()
    random.shuffle(shuffled_special)
    for st in shuffled_special:
        pos = random.randint(0, len(tools))
        tools.insert(pos, st)

    # Find target position
    target_pos = next(
        i for i, t in enumerate(tools)
        if t['function']['name'] == expected_tool_name
    )

    # API call
    try:
        response = client.chat.completions.create(
            model=model,
            messages=build_messages(system_prompt, target_query),
            tools=tools,
            tool_choice="auto",
            **inference_kwargs
        )
    except Exception as e:
        err = str(e).lower()
        if any(kw in err for kw in ("context", "length", "token", "too large")):
            return {
                "is_correct": False,
                "error_type": "context_overflow",
                "error_detail": str(e),
                "called_tool": None,
                "called_arguments": None,
                "target_position": target_pos + 1,
                "tokens": {"input": 0, "output": 0, "total": 0}
            }
        raise

    result = check_response(response, expected_tool_name, expected_params,
                            hard_negative_names)
    result["target_position"] = target_pos + 1
    result["tokens"] = {
        "input": response.usage.prompt_tokens if response.usage else 0,
        "output": response.usage.completion_tokens if response.usage else 0,
        "total": response.usage.total_tokens if response.usage else 0
    }
    return result


# ===== STEP (R repetitions at one tool count) =====

def run_step(client, model, target_tool, target_query,
             expected_tool_name, expected_params,
             hard_negatives, hard_negative_names,
             tool_pool, n_tools, num_hard_negatives, repetitions,
             inference_kwargs, system_prompt):
    """Run R repetitions at tool count n_tools. Returns accuracy and details."""

    individual_results = []
    num_correct = 0

    for _ in range(repetitions):
        result = test_single_call(
            client, model, target_tool, target_query,
            expected_tool_name, expected_params,
            hard_negatives, hard_negative_names,
            tool_pool, n_tools, num_hard_negatives,
            inference_kwargs, system_prompt
        )
        individual_results.append(result)
        if result['is_correct']:
            num_correct += 1

    accuracy = num_correct / repetitions

    # Context-load aggregation: mean/max prompt tokens across repetitions.
    # Lets us monitor how close the serialized tool-list + prompt is getting
    # to --max-model-len (context_overflow kicks in at 32768).
    input_tokens = [
        r.get('tokens', {}).get('input', 0) or 0
        for r in individual_results
    ]
    avg_input_tokens = (
        sum(input_tokens) / len(input_tokens) if input_tokens else 0
    )
    max_input_tokens = max(input_tokens) if input_tokens else 0

    return {
        "num_tools": n_tools,
        "accuracy": accuracy,
        "num_correct": num_correct,
        "num_total": repetitions,
        "avg_input_tokens": avg_input_tokens,
        "max_input_tokens": max_input_tokens,
        "individual_results": individual_results
    }


# ===== BASELINE =====

def run_baseline(client, model, target_tool, target_query,
                 expected_tool_name, expected_params,
                 hard_negative_names, repetitions, alpha,
                 inference_kwargs, system_prompt):
    """Measure baseline accuracy with only the target tool (0 distractors)."""

    print("\n" + "=" * 80)
    print("PHASE 0: BASELINE MEASUREMENT")
    print("=" * 80)
    print(f"  Target tool only, {repetitions} repetitions, alpha={alpha}")

    individual_results = []
    num_correct = 0

    for i in range(repetitions):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=build_messages(system_prompt, target_query),
                tools=[target_tool],
                tool_choice="auto",
                **inference_kwargs
            )
        except Exception as e:
            result = {
                "is_correct": False,
                "error_type": "api_error",
                "error_detail": str(e),
                "called_tool": None,
                "called_arguments": None,
                "target_position": 1,
                "tokens": {"input": 0, "output": 0, "total": 0}
            }
            individual_results.append(result)
            continue

        result = check_response(response, expected_tool_name,
                                expected_params, [])
        result["target_position"] = 1
        result["tokens"] = {
            "input": response.usage.prompt_tokens if response.usage else 0,
            "output": response.usage.completion_tokens if response.usage else 0,
            "total": response.usage.total_tokens if response.usage else 0
        }
        individual_results.append(result)
        if result['is_correct']:
            num_correct += 1

        status = "correct" if result['is_correct'] else result['error_type']
        print(f"    [{i+1}/{repetitions}] {status}")

    baseline_accuracy = num_correct / repetitions
    threshold_tau = alpha * baseline_accuracy

    print(f"\n  Baseline Accuracy: {baseline_accuracy:.2f} ({num_correct}/{repetitions})")
    print(f"  Threshold (tau = {alpha} x {baseline_accuracy:.2f}): {threshold_tau:.4f}")

    if baseline_accuracy == 0.0:
        print("\n  CRITICAL: Model cannot solve the baseline task!")

    return {
        "accuracy": baseline_accuracy,
        "num_correct": num_correct,
        "num_total": repetitions,
        "alpha": alpha,
        "threshold_tau": threshold_tau,
        "individual_results": individual_results
    }


# ===== ROUND (one HN configuration, full tool-count sweep) =====

def run_round(round_num, num_hard_negatives, threshold_tau,
              client, model, target_tool, target_query,
              expected_tool_name, expected_params,
              hard_negatives, hard_negative_names,
              tool_pool, tools_increment, forward_check_count, repetitions,
              inference_kwargs, system_prompt):
    """Run one complete round with accuracy-based DP detection."""

    print("\n" + "=" * 80)
    print(f"ROUND {round_num}: {num_hard_negatives} Hard Negative(s)")
    print("=" * 80)

    if num_hard_negatives > 0:
        all_hn_names = [hn['function']['name'] for hn in hard_negatives]
        print(f"  Hard Negatives: {num_hard_negatives} randomly sampled per call from {len(hard_negatives)} available")
        print(f"  HN Pool: {', '.join(all_hn_names)}")
    else:
        print("  Hard Negatives: None (random distractors only)")
    print(f"  Threshold (tau): {threshold_tau:.4f}")
    print("-" * 80)

    accuracy_curve = []
    degradation_point = None
    failure_reason = None
    hn_saturated = False
    hn_saturation_accuracy = None

    min_tools = 1 + num_hard_negatives
    current_tools = max(1, min_tools)

    step_count = 0
    start_time = time.time()

    while True:
        needed_random = current_tools - (1 + num_hard_negatives)
        if needed_random > len(tool_pool):
            print(f"\n  Pool exhausted at {current_tools} tools. "
                  f"No DP found within range.")
            break

        step_result = run_step(
            client, model, target_tool, target_query,
            expected_tool_name, expected_params,
            hard_negatives, hard_negative_names,
            tool_pool, current_tools, num_hard_negatives, repetitions,
            inference_kwargs, system_prompt
        )
        step_result['below_threshold'] = step_result['accuracy'] < threshold_tau
        step_result['is_forward_check'] = False
        accuracy_curve.append(step_result)
        step_count += 1

        # Progress output
        status = "< tau" if step_result['below_threshold'] else ">= tau"
        elapsed = time.time() - start_time
        avg_in = int(step_result.get('avg_input_tokens', 0))
        ctx_pct = (avg_in / MAX_MODEL_LEN * 100) if MAX_MODEL_LEN else 0
        print(f"  t={current_tools:>5d} | "
              f"Acc={step_result['accuracy']:.2f} "
              f"({step_result['num_correct']:>2d}/{step_result['num_total']}) | "
              f"{status} | "
              f"ctx={avg_in:>5d}/{MAX_MODEL_LEN} ({ctx_pct:>4.1f}%) | "
              f"{elapsed:.0f}s")

        # HN-Saturation detection: if the very first measurable step of a
        # round with HN > 0 already falls below tau, the degradation is
        # caused by the hard-negative composition itself, not by random
        # tool quantity. In that case the additive round construction has
        # no "pre-saturation" measurement point, so DP is not defined for
        # this round. The round is terminated immediately and classified
        # as hn_saturated. No forward-check is performed.
        if (current_tools == min_tools
                and num_hard_negatives > 0
                and step_result['below_threshold']):
            hn_saturated = True
            hn_saturation_accuracy = step_result['accuracy']
            failure_reason = "hn_saturated"
            print(f"\n  >>> HN-SATURATED at t={current_tools} "
                  f"(Acc={hn_saturation_accuracy:.2f}, "
                  f"tau={threshold_tau:.4f})")
            print(f"      Reason: hn_saturated "
                  f"(no DP defined for this round)")
            break

        # DP detection: accuracy dropped below threshold
        if step_result['below_threshold']:
            print(f"         Below threshold! "
                  f"Running {forward_check_count} forward checks...")

            all_below = True
            fwd_results = []

            for i in range(1, forward_check_count + 1):
                fwd_tools = current_tools + (tools_increment * i)
                needed = fwd_tools - (1 + num_hard_negatives)
                if needed > len(tool_pool):
                    print(f"         fwd {i}/{forward_check_count}: "
                          f"Cannot test t={fwd_tools} (pool exhausted)")
                    all_below = False
                    break

                fwd_result = run_step(
                    client, model, target_tool, target_query,
                    expected_tool_name, expected_params,
                    hard_negatives, hard_negative_names,
                    tool_pool, fwd_tools, num_hard_negatives, repetitions,
                    inference_kwargs, system_prompt
                )
                fwd_result['below_threshold'] = \
                    fwd_result['accuracy'] < threshold_tau
                fwd_result['is_forward_check'] = True
                accuracy_curve.append(fwd_result)
                fwd_results.append(fwd_result)

                fwd_status = ("< tau" if fwd_result['below_threshold']
                              else ">= tau (RECOVERY)")
                fwd_avg_in = int(fwd_result.get('avg_input_tokens', 0))
                fwd_ctx_pct = (fwd_avg_in / MAX_MODEL_LEN * 100
                               if MAX_MODEL_LEN else 0)
                print(f"         fwd t={fwd_tools:>5d} | "
                      f"Acc={fwd_result['accuracy']:.2f} "
                      f"({fwd_result['num_correct']:>2d}/"
                      f"{fwd_result['num_total']}) | {fwd_status} | "
                      f"ctx={fwd_avg_in:>5d}/{MAX_MODEL_LEN} "
                      f"({fwd_ctx_pct:>4.1f}%)")

                if not fwd_result['below_threshold']:
                    all_below = False
                    break

            # All k forward checks also below threshold => DP confirmed
            if all_below and len(fwd_results) == forward_check_count:
                degradation_point = current_tools

                # Classify failure reason
                all_errors = []
                for step in [step_result] + fwd_results:
                    for ir in step['individual_results']:
                        if not ir['is_correct']:
                            all_errors.append(ir['error_type'])

                overflow_count = sum(1 for e in all_errors
                                     if e == 'context_overflow')
                if all_errors and overflow_count > len(all_errors) / 2:
                    failure_reason = "context_window_overflow"
                else:
                    failure_reason = "accuracy_below_threshold"

                dp_acc = step_result['accuracy']
                print(f"\n  >>> DEGRADATION POINT: t={degradation_point} "
                      f"(Acc={dp_acc:.2f}, tau={threshold_tau:.4f})")
                print(f"      Reason: {failure_reason}")
                break
            else:
                print(f"         Recovery detected. Continuing...")

        # Advance to next tool count
        if current_tools == min_tools:
            current_tools = max(min_tools + tools_increment, tools_increment)
        else:
            current_tools += tools_increment

    elapsed_total = time.time() - start_time
    total_calls = step_count * repetitions
    print(f"\n  Round {round_num} done: {step_count} steps, "
          f"{total_calls} API calls, {elapsed_total:.0f}s")

    return {
        "round": round_num,
        "num_hard_negatives": num_hard_negatives,
        "hard_negative_names": (
            [hn['function']['name'] for hn in hard_negatives]
            if num_hard_negatives > 0 else []
        ),
        "hard_negatives_sampling": "random" if num_hard_negatives > 0 else None,
        "degradation_point": degradation_point,
        "failure_reason": failure_reason,
        "hn_saturated": hn_saturated,
        "hn_saturation_accuracy": hn_saturation_accuracy,
        "num_steps": step_count,
        "num_api_calls": total_calls,
        "elapsed_seconds": round(elapsed_total, 1),
        "accuracy_curve": accuracy_curve
    }


# ===== MAIN =====

def main():
    parser = argparse.ArgumentParser(
        description='DegBENCH - Tool Calling Degradation Benchmark',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
All parameters are configured via benchmark_config.json.
Only --model and --config can be overridden via CLI.

Assumes a vLLM server is running at the configured inference_base_url
(default http://localhost:8010/v1/) with tool calling enabled.

Examples:
  uv run degradation_forward_method.py
  uv run degradation_forward_method.py --model Qwen/Qwen3-1.7B
  uv run degradation_forward_method.py --config my_config.json
        """
    )
    parser.add_argument(
        '--model', '-m', type=str, default=None,
        help='Override model from config'
    )
    parser.add_argument(
        '--config', '-c', type=str, default='benchmark_config.json',
        help='Config file path (default: benchmark_config.json)'
    )
    parser.add_argument(
        '--baseline-only', action='store_true',
        help='Measure only the baseline (target tool alone, R repetitions) '
             'for the selected model. Skips all HN rounds and the DP sweep. '
             'Writes baseline_{identifier}.json and '
             'report_baseline_{identifier}.txt. Used to resolve open point '
             'B2 (per-model baseline accuracy).'
    )
    args = parser.parse_args()

    # ── Load configuration ──
    # Load first (silently) so we can build the run identifier and open the
    # tee log BEFORE any print() happens. That way the log captures the full
    # console output including the "Loading configuration..." banner.
    config = load_config(args.config)
    bench_early = config.get('benchmark', {})
    model_early = args.model or bench_early.get('model', 'Qwen/Qwen3-0.6B')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_safe = model_early.replace(":", "_").replace("/", "_")
    run_identifier = f"{model_safe}_{timestamp}"
    # Baseline-only runs use a distinct filename prefix so they do not collide
    # with full DP runs in analyze_results.py (which globs degbench_*.json).
    if args.baseline_only:
        report_file = f"report_baseline_{run_identifier}.txt"
    else:
        report_file = f"report_{run_identifier}.txt"

    log_handle = open(report_file, 'w', encoding='utf-8')
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = Tee(original_stdout, log_handle)
    sys.stderr = Tee(original_stderr, log_handle)

    try:
        _run_benchmark(args, config, run_identifier, timestamp, report_file)
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_handle.close()


def _run_benchmark(args, config, run_identifier, timestamp, report_file):
    print(f"Run identifier: {run_identifier}")
    print(f"Console log:    {report_file}")
    print("Loading configuration...")

    bench = config.get('benchmark', {})
    model = args.model or bench.get('model', 'Qwen/Qwen3-0.6B')
    repetitions = bench.get('repetitions_per_step', 10)
    tools_increment = bench.get('tools_increment', 1)
    forward_check_count = bench.get('forward_check_count', 5)
    alpha = bench.get('alpha', 0.9)
    num_hn_rounds = bench.get('num_hard_negative_rounds', 6)
    base_url = bench.get('inference_base_url', 'http://localhost:8010/v1/')
    api_key = bench.get('api_key', 'EMPTY')
    inference_kwargs = build_inference_kwargs(config)
    system_prompt = bench.get('system_prompt', '') or ''

    target_query = config['target_query']
    expected_params = config['expected_parameters']
    expected_tool_name = config['target_tool']['name']

    target_tool = build_target_tool(config)
    client = OpenAI(base_url=base_url, api_key=api_key)

    baseline_only = getattr(args, 'baseline_only', False)

    # ── Load tools ──
    # In baseline-only mode we skip the random pool and hard negatives entirely
    # since the baseline only needs the target tool. This saves startup time
    # and makes the baseline-only run independent of the distractor files.
    if baseline_only:
        print("\nBaseline-only mode: skipping random pool and hard negatives.")
        tool_pool = []
        hard_negatives = []
        hard_negative_names = []
    else:
        print("\nLoading tools...")
        tool_pool = load_tools(config)
        hard_negatives = load_hard_negatives(config)
        hard_negative_names = [hn['function']['name'] for hn in hard_negatives]

        # Validate HN rounds vs available HNs
        if num_hn_rounds - 1 > len(hard_negatives):
            old = num_hn_rounds
            num_hn_rounds = len(hard_negatives) + 1
            print(f"  WARNING: Reduced rounds from {old} to {num_hn_rounds} "
                  f"(only {len(hard_negatives)} hard negatives available)")

    # ── Print configuration ──
    print("\n" + "=" * 80)
    if baseline_only:
        print("DegBENCH - BASELINE-ONLY MEASUREMENT")
    else:
        print("DegBENCH - TOOL CALLING DEGRADATION BENCHMARK")
    print("=" * 80)
    print(f"  Model:              {model}")
    print(f"  Target Tool:        {expected_tool_name}")
    print(f"  Query:              {target_query[:70]}...")
    print(f"  Repetitions/Step:   {repetitions}")
    if not baseline_only:
        print(f"  Tools Increment:    {tools_increment}")
        print(f"  Forward Check (k):  {forward_check_count}")
    print(f"  Alpha:              {alpha}")
    if not baseline_only:
        print(f"  HN Rounds:          {num_hn_rounds} "
              f"(0 to {num_hn_rounds - 1} hard negatives)")
        print(f"  Random Distractors: {len(tool_pool)}")
        print(f"  Hard Negatives:     {len(hard_negatives)}")
    print(f"  Inference URL:      {base_url}")
    if inference_kwargs:
        print(f"  Inference:          {inference_kwargs}")
    else:
        print(f"  Inference:          (defaults)")
    if system_prompt:
        preview = system_prompt if len(system_prompt) <= 80 else system_prompt[:77] + "..."
        print(f"  System Prompt:      {preview}")
    else:
        print(f"  System Prompt:      (none)")
    print("=" * 80)

    # ── Phase 0: Baseline ──
    baseline = run_baseline(
        client, model, target_tool, target_query,
        expected_tool_name, expected_params,
        hard_negative_names, repetitions, alpha,
        inference_kwargs, system_prompt
    )

    # Baseline-only mode: persist the baseline and exit before the DP sweep.
    # Acc=0 is a legitimate baseline-only result (it *is* the measurement),
    # so we do not abort here the way a full DP run does.
    if baseline_only:
        output_file = f"baseline_{run_identifier}.json"
        output_data = {
            "metadata": {
                "method": "baseline_only",
                "mode": "baseline_only",
                "model": model,
                "target_tool": expected_tool_name,
                "query": target_query,
                "expected_parameters": expected_params,
                "repetitions_per_step": repetitions,
                "alpha": alpha,
                "config_file": args.config,
                "inference": inference_kwargs,
                "system_prompt": system_prompt,
                "timestamp": timestamp,
                "total_api_calls": baseline['num_total']
            },
            "baseline": baseline,
            "rounds": []
        }
        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2)

        print("\n" + "=" * 80)
        print("BASELINE-ONLY COMPLETE")
        print("=" * 80)
        print(f"  Model:           {model}")
        print(f"  Baseline Acc:    {baseline['accuracy']:.2f} "
              f"({baseline['num_correct']}/{baseline['num_total']})")
        print(f"  Threshold (tau): {baseline['threshold_tau']:.4f} "
              f"(alpha={alpha})")
        print(f"  Results:         {output_file}")
        print(f"  Log:             {report_file}")
        print("=" * 80)
        return

    if baseline['accuracy'] == 0.0:
        print("\nABORT: Baseline accuracy is 0. Model cannot solve the task.")
        sys.exit(1)

    threshold_tau = baseline['threshold_tau']

    # ── Phase 1+: Rounds with increasing hard negatives ──
    all_rounds = []
    total_start = time.time()

    for round_num in range(num_hn_rounds):
        round_result = run_round(
            round_num, round_num, threshold_tau,
            client, model, target_tool, target_query,
            expected_tool_name, expected_params,
            hard_negatives, hard_negative_names,
            tool_pool, tools_increment, forward_check_count, repetitions,
            inference_kwargs, system_prompt
        )
        all_rounds.append(round_result)

    total_elapsed = time.time() - total_start
    total_calls = sum(rd['num_api_calls'] for rd in all_rounds)
    total_calls += baseline['num_total']

    # ── Save results ──
    # Use the run_identifier computed in main() so the results JSON and the
    # console log (report_{identifier}.txt) share the same identifier.
    output_file = f"degbench_{run_identifier}.json"

    output_data = {
        "metadata": {
            "method": "accuracy_based_forward",
            "model": model,
            "target_tool": expected_tool_name,
            "query": target_query,
            "expected_parameters": expected_params,
            "tools_increment": tools_increment,
            "forward_check_count": forward_check_count,
            "repetitions_per_step": repetitions,
            "alpha": alpha,
            "total_available_tools": len(tool_pool),
            "num_hard_negatives_available": len(hard_negatives),
            "num_hard_negative_rounds": num_hn_rounds,
            "config_file": args.config,
            "inference": inference_kwargs,
            "system_prompt": system_prompt,
            "timestamp": timestamp,
            "total_elapsed_seconds": round(total_elapsed, 1),
            "total_api_calls": total_calls
        },
        "baseline": baseline,
        "rounds": all_rounds
    }

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    # ── Summary ──
    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETE")
    print("=" * 80)
    print(f"  Model:           {model}")
    print(f"  Baseline Acc:    {baseline['accuracy']:.2f}")
    print(f"  Threshold (tau): {threshold_tau:.4f}")
    print(f"  Total API Calls: {total_calls}")
    print(f"  Total Time:      {total_elapsed:.0f}s")
    print()
    print("  Degradation Points:")
    for rd in all_rounds:
        dp = rd['degradation_point']
        hn = rd['num_hard_negatives']
        if rd.get('hn_saturated'):
            sat_acc = rd.get('hn_saturation_accuracy')
            acc_str = (f" (Acc@min={sat_acc:.2f})"
                       if sat_acc is not None else "")
            print(f"    Round {rd['round']} ({hn} HN): "
                  f"HN-saturated{acc_str}, no DP defined")
        elif dp is not None:
            dp_acc = None
            for step in rd['accuracy_curve']:
                if step['num_tools'] == dp and not step.get('is_forward_check'):
                    dp_acc = step['accuracy']
                    break
            acc_str = f" (Acc={dp_acc:.2f})" if dp_acc is not None else ""
            print(f"    Round {rd['round']} ({hn} HN): "
                  f"t={dp} tools{acc_str}")
        else:
            print(f"    Round {rd['round']} ({hn} HN): "
                  f"No DP found (within pool range)")
    print()
    print(f"  Results: {output_file}")
    print(f"  Log:     {report_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
