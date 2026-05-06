#!/usr/bin/env python3
"""
DegBENCH Result CLI — Minimal query interface for degbench_*.json result files.

Usage: uv run degbench_cli.py <command> [options]
"""

import json
import glob
import argparse
import sys
from pathlib import Path
from collections import Counter


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_results(filepaths):
    results = {}
    for fp in filepaths:
        try:
            with open(fp, 'r') as f:
                data = json.load(f)
            results[fp] = data
        except Exception as e:
            print(f"Error loading {fp}: {e}", file=sys.stderr)
    return results


RESULTS_DIR = Path(__file__).parent / "results"


def resolve_files(args):
    if args.files:
        files = []
        for pattern in args.files:
            matched = sorted(glob.glob(pattern))
            files.extend(matched if matched else [pattern])
        return files
    return sorted(glob.glob(str(RESULTS_DIR / "degbench_*.json")))


def filter_by_model(results, model_filter):
    if not model_filter:
        return results
    return {fp: d for fp, d in results.items()
            if model_filter.lower() in d['metadata']['model'].lower()}


def model_short(name):
    return name.split('/')[-1] if '/' in name else name


def get_round(data, round_num):
    for rd in data.get('rounds', []):
        if rd['round'] == round_num:
            return rd
    return None


def regular_steps(rd):
    return [s for s in rd.get('accuracy_curve', [])
            if not s.get('is_forward_check', False)]


def fwd_steps(rd):
    return [s for s in rd.get('accuracy_curve', [])
            if s.get('is_forward_check', False)]


def find_step_at_tools(rd, num_tools):
    for s in rd.get('accuracy_curve', []):
        if s['num_tools'] == num_tools and not s.get('is_forward_check', False):
            return s
    return None


def collect_all_errors(data, round_num=None):
    errors = Counter()
    total = 0
    rounds = data.get('rounds', [])
    if round_num is not None:
        rounds = [rd for rd in rounds if rd['round'] == round_num]
    for rd in rounds:
        for step in rd.get('accuracy_curve', []):
            for ir in step.get('individual_results', []):
                errors[ir.get('error_type', 'unknown')] += 1
                total += 1
    return errors, total


# ── Table Helpers ─────────────────────────────────────────────────────────────

def fmt_table(headers, rows, sep=" | "):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    hline = sep.join(h.ljust(widths[i]) for i, h in enumerate(headers))
    divider = sep.join("-" * widths[i] for i in range(len(headers)))
    lines = [hline, divider]
    for row in rows:
        lines.append(sep.join(str(c).ljust(widths[i]) for i, c in enumerate(row)))
    return "\n".join(lines)


def print_section(title):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_overview(args):
    results = load_results(resolve_files(args))
    if not results:
        print("No result files found.")
        return

    for fp, data in results.items():
        meta = data['metadata']
        bl = data.get('baseline', {})
        model = meta['model']
        print_section(f"{model_short(model)}  [{Path(fp).name}]")

        print(f"  Baseline Acc:  {bl.get('accuracy', 'N/A')}")
        print(f"  Threshold tau: {bl.get('threshold_tau', 'N/A')}")
        print(f"  Alpha:         {meta['alpha']}")
        print(f"  Repetitions:   {meta['repetitions_per_step']}")
        print(f"  Forward k:     {meta['forward_check_count']}")
        print(f"  API Calls:     {meta.get('total_api_calls', 'N/A')}")
        print(f"  Runtime:       {meta.get('total_elapsed_seconds', 0):.1f}s")

        headers = ["Round", "HN", "DP", "Reason", "Steps", "Fwd"]
        rows = []
        for rd in data['rounds']:
            dp = rd.get('degradation_point')
            sat = rd.get('hn_saturated', False)
            sat_acc = rd.get('hn_saturation_accuracy')
            if sat:
                dp_str = f"sat.@{sat_acc:.2f}" if sat_acc is not None else "sat."
            else:
                dp_str = str(dp) if dp is not None else "-"
            reason = rd.get('failure_reason') or '-'
            reg = regular_steps(rd)
            fwd = fwd_steps(rd)
            rows.append([rd['round'], rd['num_hard_negatives'], dp_str, reason, len(reg), len(fwd)])
        print()
        print(fmt_table(headers, rows))
    print()


def cmd_dp(args):
    results = filter_by_model(load_results(resolve_files(args)), args.model)
    if not results:
        print("No result files found.")
        return

    if args.compare and len(results) > 1:
        # Cross-model DP comparison table
        print_section("Degradation Points Comparison")
        all_hns = sorted({rd['num_hard_negatives'] for d in results.values() for rd in d['rounds']})
        headers = ["HN"] + [model_short(d['metadata']['model']) for d in results.values()]
        rows = []
        for hn in all_hns:
            row = [str(hn)]
            for data in results.values():
                cell = "-"
                for rd in data['rounds']:
                    if rd['num_hard_negatives'] == hn:
                        dp = rd.get('degradation_point')
                        sat = rd.get('hn_saturated', False)
                        sat_acc = rd.get('hn_saturation_accuracy')
                        if sat:
                            cell = f"sat.@{sat_acc:.2f}" if sat_acc is not None else "sat."
                        elif dp is not None:
                            cell = str(dp)
                        break
                row.append(cell)
            rows.append(row)
        print(fmt_table(headers, rows))
        print()
        return

    for fp, data in results.items():
        meta = data['metadata']
        bl = data.get('baseline', {})
        tau = bl.get('threshold_tau', 0)
        print_section(f"Degradation Points: {model_short(meta['model'])}")
        print(f"  Baseline: {bl.get('accuracy', 'N/A')}, Tau: {tau}")

        baseline_dp = None
        headers = ["Round", "HN", "DP", "Acc@DP", "Acc@DP-1", "Reason", "Delta vs R0"]
        rows = []

        for rd in data['rounds']:
            dp = rd.get('degradation_point')
            sat = rd.get('hn_saturated', False)
            sat_acc = rd.get('hn_saturation_accuracy')
            hn = rd['num_hard_negatives']
            reason = rd.get('failure_reason') or '-'

            if rd['round'] == 0 and dp is not None:
                baseline_dp = dp

            if sat:
                dp_str = f"sat.@{sat_acc:.2f}" if sat_acc is not None else "sat."
                acc_at_dp = f"{sat_acc:.2f}" if sat_acc is not None else "-"
                acc_before = "-"
                delta = "-"
            elif dp is not None:
                dp_str = str(dp)
                step_at = find_step_at_tools(rd, dp)
                acc_at_dp = f"{step_at['accuracy']:.2f}" if step_at else "-"
                step_before = find_step_at_tools(rd, dp - 1)
                acc_before = f"{step_before['accuracy']:.2f}" if step_before else "-"
                if baseline_dp:
                    change = dp - baseline_dp
                    pct = (change / baseline_dp) * 100
                    delta = f"{change:+d} ({pct:+.1f}%)"
                else:
                    delta = "-"
            else:
                dp_str = "-"
                acc_at_dp = "-"
                acc_before = "-"
                delta = "-"

            rows.append([rd['round'], hn, dp_str, acc_at_dp, acc_before, reason, delta])

        print(fmt_table(headers, rows))
    print()


def cmd_accuracy(args):
    results = filter_by_model(load_results(resolve_files(args)), args.model)
    if not results:
        print("No result files found.")
        return

    range_start, range_end = 0, float('inf')
    if args.range:
        parts = args.range.split(':')
        range_start = int(parts[0]) if parts[0] else 0
        range_end = int(parts[1]) if len(parts) > 1 and parts[1] else float('inf')

    for fp, data in results.items():
        meta = data['metadata']
        rounds_to_show = data['rounds']
        if args.round is not None:
            rounds_to_show = [rd for rd in rounds_to_show if rd['round'] == args.round]

        for rd in rounds_to_show:
            if args.include_forward:
                steps = list(rd.get('accuracy_curve', []))
            else:
                steps = regular_steps(rd)
            steps = [s for s in steps if range_start <= s['num_tools'] <= range_end]
            if not steps:
                continue

            title = f"{model_short(meta['model'])} Round {rd['round']} ({rd['num_hard_negatives']} HN)"
            if not args.csv:
                print_section(title)

            if args.include_forward:
                headers = ["Tools", "Type", "Accuracy", "Correct", "Below Tau", "Avg Tokens"]
                rows = []
                for s in steps:
                    rows.append([
                        s['num_tools'],
                        "fwd" if s.get('is_forward_check') else "reg",
                        f"{s['accuracy']:.2f}",
                        f"{s['num_correct']}/{s['num_total']}",
                        "YES" if s.get('below_threshold') else "",
                        f"{s.get('avg_input_tokens', 0):.0f}"
                    ])
            else:
                headers = ["Tools", "Accuracy", "Correct", "Below Tau", "Avg Tokens"]
                rows = []
                for s in steps:
                    rows.append([
                        s['num_tools'],
                        f"{s['accuracy']:.2f}",
                        f"{s['num_correct']}/{s['num_total']}",
                        "YES" if s.get('below_threshold') else "",
                        f"{s.get('avg_input_tokens', 0):.0f}"
                    ])

            if args.csv:
                print(f"# {title}")
                print(",".join(headers))
                for r in rows:
                    print(",".join(str(c) for c in r))
                print()
            else:
                print(fmt_table(headers, rows))
    if not args.csv:
        print()


def cmd_errors(args):
    results = filter_by_model(load_results(resolve_files(args)), args.model)
    if not results:
        print("No result files found.")
        return

    for fp, data in results.items():
        meta = data['metadata']
        print_section(f"Error Analysis: {model_short(meta['model'])}")

        if args.at_tools is not None:
            # Error distribution at specific tool count
            rounds_to_show = data['rounds']
            if args.round is not None:
                rounds_to_show = [rd for rd in rounds_to_show if rd['round'] == args.round]

            for rd in rounds_to_show:
                step = find_step_at_tools(rd, args.at_tools)
                if not step:
                    continue
                print(f"\n  Round {rd['round']} ({rd['num_hard_negatives']} HN) @ {args.at_tools} tools:")
                errors = Counter(ir.get('error_type', 'unknown') for ir in step.get('individual_results', []))
                total = step['num_total']
                for etype, count in errors.most_common():
                    pct = (count / total) * 100
                    print(f"    {etype:>30}: {count:>4} ({pct:5.1f}%)")

        elif args.type:
            # Filter to specific error type with details
            rounds_to_show = data['rounds']
            if args.round is not None:
                rounds_to_show = [rd for rd in rounds_to_show if rd['round'] == args.round]

            for rd in rounds_to_show:
                details = Counter()
                count = 0
                for step in rd.get('accuracy_curve', []):
                    for ir in step.get('individual_results', []):
                        if ir.get('error_type') == args.type:
                            count += 1
                            detail_key = ir.get('called_tool') or ir.get('error_detail', '?')
                            details[detail_key] += 1
                if count > 0:
                    print(f"\n  Round {rd['round']} ({rd['num_hard_negatives']} HN): {count}x {args.type}")
                    for key, cnt in details.most_common():
                        print(f"    {key:>40}: {cnt:>4}x")

        else:
            # Aggregate error summary
            round_num = args.round
            errors, total = collect_all_errors(data, round_num)
            if total > 0:
                scope = f"Round {round_num}" if round_num is not None else "All Rounds"
                print(f"\n  Scope: {scope} ({total} calls)")
                for etype, count in errors.most_common():
                    pct = (count / total) * 100
                    print(f"    {etype:>30}: {count:>6} ({pct:5.1f}%)")
    print()


def cmd_confusion(args):
    results = filter_by_model(load_results(resolve_files(args)), args.model)
    if not results:
        print("No result files found.")
        return

    for fp, data in results.items():
        meta = data['metadata']
        print_section(f"HN Confusion: {model_short(meta['model'])}")

        for rd in data['rounds']:
            if rd['num_hard_negatives'] == 0:
                continue
            hn_errors = Counter()
            other_errors = 0
            total_errors = 0
            for step in rd.get('accuracy_curve', []):
                for ir in step.get('individual_results', []):
                    if ir.get('error_type') == 'wrong_tool_hard_negative':
                        hn_errors[ir.get('called_tool', '?')] += 1
                        total_errors += 1
                    elif not ir.get('is_correct'):
                        other_errors += 1
                        total_errors += 1

            if not hn_errors and other_errors == 0:
                continue

            print(f"\n  Round {rd['round']} ({rd['num_hard_negatives']} HN):")
            if hn_errors:
                for tool, cnt in hn_errors.most_common():
                    print(f"    {tool:>40}: {cnt:>4}x")
                hn_total = sum(hn_errors.values())
                print(f"    {'HN errors total':>40}: {hn_total:>4}")
                print(f"    {'Other errors':>40}: {other_errors:>4}")
            else:
                print(f"    No HN confusion (other errors: {other_errors})")
    print()


def cmd_tokens(args):
    results = filter_by_model(load_results(resolve_files(args)), args.model)
    if not results:
        print("No result files found.")
        return

    ctx_window = 32768

    for fp, data in results.items():
        meta = data['metadata']
        rounds_to_show = data['rounds']
        if args.round is not None:
            rounds_to_show = [rd for rd in rounds_to_show if rd['round'] == args.round]

        for rd in rounds_to_show:
            steps = regular_steps(rd)
            if not steps:
                continue

            title = f"{model_short(meta['model'])} Round {rd['round']} ({rd['num_hard_negatives']} HN)"
            print_section(title)

            headers = ["Tools", "Avg Input", "Max Input", "Avg Output", "Ctx %"]
            rows = []
            overflow_at = None
            for s in steps:
                avg_in = s.get('avg_input_tokens', 0)
                max_in = s.get('max_input_tokens', 0)
                # Calculate avg output from individual results
                ind = s.get('individual_results', [])
                avg_out = sum(ir.get('tokens', {}).get('output', 0) for ir in ind) / max(len(ind), 1)
                ctx_pct = (max_in / ctx_window) * 100
                rows.append([
                    s['num_tools'],
                    f"{avg_in:.0f}",
                    str(max_in),
                    f"{avg_out:.0f}",
                    f"{ctx_pct:.1f}%"
                ])
                # Check for context overflow
                if overflow_at is None:
                    has_overflow = any(ir.get('error_type') == 'context_overflow' for ir in ind)
                    if has_overflow:
                        overflow_at = s['num_tools']

            print(fmt_table(headers, rows))
            if overflow_at:
                print(f"\n  Context overflow first at: {overflow_at} tools")
            else:
                last = steps[-1]
                max_tok = last.get('max_input_tokens', 0)
                print(f"\n  Peak context utilization: {max_tok}/{ctx_window} ({(max_tok/ctx_window)*100:.1f}%)")
    print()


def cmd_compare(args):
    results = load_results(resolve_files(args))
    if not results:
        print("No result files found.")
        return

    if len(results) < 2:
        print("Need at least 2 result files for comparison.")
        return

    if args.at_tools:
        tool_count = args.at_tools
        print_section(f"Cross-Model Comparison @ {tool_count} Tools")

        all_hns = sorted({rd['num_hard_negatives'] for d in results.values() for rd in d['rounds']})

        for hn in all_hns:
            print(f"\n  --- {hn} Hard Negatives ---")

            if args.metric == 'errors':
                headers = ["Model", "correct", "wrong_tool", "wrong_hn", "no_call", "wrong_p", "miss_p", "parse", "ctx_ovf"]
                rows = []
                for data in results.values():
                    model = model_short(data['metadata']['model'])
                    for rd in data['rounds']:
                        if rd['num_hard_negatives'] != hn:
                            continue
                        step = find_step_at_tools(rd, tool_count)
                        if not step:
                            continue
                        errs = Counter(ir.get('error_type', '?') for ir in step.get('individual_results', []))
                        n = step['num_total']
                        rows.append([model] + [
                            f"{errs.get(et, 0)}/{n}" for et in
                            ['correct', 'wrong_tool', 'wrong_tool_hard_negative', 'no_tool_call',
                             'wrong_params', 'missing_params', 'parse_error', 'context_overflow']
                        ])
                if rows:
                    print(fmt_table(headers, rows))
            else:
                headers = ["Model", "Accuracy", "Correct/Total"]
                rows = []
                for data in results.values():
                    model = model_short(data['metadata']['model'])
                    for rd in data['rounds']:
                        if rd['num_hard_negatives'] != hn:
                            continue
                        step = find_step_at_tools(rd, tool_count)
                        if not step:
                            continue
                        rows.append([model, f"{step['accuracy']:.2f}", f"{step['num_correct']}/{step['num_total']}"])
                if rows:
                    print(fmt_table(headers, rows))
    else:
        # General comparison: DP table
        cmd_dp_compare_internal(results)
    print()


def cmd_dp_compare_internal(results):
    print_section("Degradation Points Comparison")
    all_hns = sorted({rd['num_hard_negatives'] for d in results.values() for rd in d['rounds']})
    headers = ["HN"] + [model_short(d['metadata']['model']) for d in results.values()]
    rows = []
    for hn in all_hns:
        row = [str(hn)]
        for data in results.values():
            cell = "-"
            for rd in data['rounds']:
                if rd['num_hard_negatives'] == hn:
                    dp = rd.get('degradation_point')
                    sat = rd.get('hn_saturated', False)
                    sat_acc = rd.get('hn_saturation_accuracy')
                    if sat:
                        cell = f"sat.@{sat_acc:.2f}" if sat_acc is not None else "sat."
                    elif dp is not None:
                        cell = str(dp)
                    break
            row.append(cell)
        rows.append(row)
    print(fmt_table(headers, rows))


def cmd_inspect(args):
    results = filter_by_model(load_results(resolve_files(args)), args.model)
    if not results:
        print("No result files found.")
        return

    if args.round is None or args.tools is None:
        print("--round and --tools are required for inspect.")
        return

    for fp, data in results.items():
        meta = data['metadata']
        rd = get_round(data, args.round)
        if not rd:
            print(f"Round {args.round} not found in {Path(fp).name}")
            continue

        step = find_step_at_tools(rd, args.tools)
        if not step:
            print(f"No step at {args.tools} tools in Round {args.round}")
            continue

        title = f"{model_short(meta['model'])} Round {args.round} @ {args.tools} tools"
        print_section(title)
        print(f"  Accuracy: {step['accuracy']:.2f} ({step['num_correct']}/{step['num_total']})")
        print()

        calls = step.get('individual_results', [])
        if args.only_errors:
            calls = [c for c in calls if not c.get('is_correct')]
        if args.limit:
            calls = calls[:args.limit]

        for i, ir in enumerate(calls):
            status = "OK" if ir.get('is_correct') else "ERR"
            print(f"  [{i+1}] {status} | {ir.get('error_type', '?')}")
            print(f"       Detail:   {ir.get('error_detail', '-')}")
            print(f"       Called:   {ir.get('called_tool', 'None')}")
            if ir.get('called_arguments'):
                args_str = json.dumps(ir['called_arguments'], ensure_ascii=False)
                if len(args_str) > 120:
                    args_str = args_str[:117] + "..."
                print(f"       Args:     {args_str}")
            print(f"       Position: {ir.get('target_position', '?')}")
            tok = ir.get('tokens', {})
            print(f"       Tokens:   in={tok.get('input', '?')} out={tok.get('output', '?')} total={tok.get('total', '?')}")
            print()
    print()


def cmd_export(args):
    results = load_results(resolve_files(args))
    if not results:
        print("No result files found.")
        return

    what = args.what or 'dp'
    fmt = args.format or 'csv'

    if what == 'dp':
        if fmt == 'csv':
            print("model,round,hn,dp,reason,hn_saturated,sat_accuracy")
            for data in results.values():
                model = data['metadata']['model']
                for rd in data['rounds']:
                    dp = rd.get('degradation_point', '')
                    reason = rd.get('failure_reason', '')
                    sat = rd.get('hn_saturated', False)
                    sat_acc = rd.get('hn_saturation_accuracy', '')
                    print(f"{model},{rd['round']},{rd['num_hard_negatives']},{dp},{reason},{sat},{sat_acc}")
        else:
            export = []
            for data in results.values():
                model = data['metadata']['model']
                for rd in data['rounds']:
                    export.append({
                        "model": model,
                        "round": rd['round'],
                        "hn": rd['num_hard_negatives'],
                        "dp": rd.get('degradation_point'),
                        "reason": rd.get('failure_reason'),
                        "hn_saturated": rd.get('hn_saturated'),
                        "sat_accuracy": rd.get('hn_saturation_accuracy')
                    })
            print(json.dumps(export, indent=2))

    elif what == 'accuracy':
        if fmt == 'csv':
            print("model,round,hn,num_tools,accuracy,correct,total,avg_input_tokens")
            for data in results.values():
                model = data['metadata']['model']
                for rd in data['rounds']:
                    for s in regular_steps(rd):
                        print(f"{model},{rd['round']},{rd['num_hard_negatives']},"
                              f"{s['num_tools']},{s['accuracy']},{s['num_correct']},"
                              f"{s['num_total']},{s.get('avg_input_tokens', 0):.0f}")
        else:
            export = []
            for data in results.values():
                model = data['metadata']['model']
                for rd in data['rounds']:
                    for s in regular_steps(rd):
                        export.append({
                            "model": model, "round": rd['round'],
                            "hn": rd['num_hard_negatives'],
                            "num_tools": s['num_tools'], "accuracy": s['accuracy'],
                            "correct": s['num_correct'], "total": s['num_total'],
                            "avg_input_tokens": s.get('avg_input_tokens', 0)
                        })
            print(json.dumps(export, indent=2))

    elif what == 'errors':
        if fmt == 'csv':
            print("model,round,hn,error_type,count")
            for data in results.values():
                model = data['metadata']['model']
                for rd in data['rounds']:
                    errors = Counter()
                    for step in rd.get('accuracy_curve', []):
                        for ir in step.get('individual_results', []):
                            errors[ir.get('error_type', 'unknown')] += 1
                    for etype, cnt in errors.most_common():
                        print(f"{model},{rd['round']},{rd['num_hard_negatives']},{etype},{cnt}")
        else:
            export = []
            for data in results.values():
                model = data['metadata']['model']
                for rd in data['rounds']:
                    errors = Counter()
                    for step in rd.get('accuracy_curve', []):
                        for ir in step.get('individual_results', []):
                            errors[ir.get('error_type', 'unknown')] += 1
                    for etype, cnt in errors.most_common():
                        export.append({"model": model, "round": rd['round'],
                                       "hn": rd['num_hard_negatives'],
                                       "error_type": etype, "count": cnt})
            print(json.dumps(export, indent=2))


def cmd_plateau(args):
    """Quantify pre-DP plateau (de)stabilisation per model and round.

    Plateau region per round = regular steps with num_tools < DP. For each region,
    we report: n_steps, sub-tau rate (Acc < tau), recovery transitions (sub-tau
    step followed by step >= tau), min/mean/stddev of Acc(t). Rounds without a
    defined DP (hn_saturated, no DP found) are reported as 'sat./n.a.' and
    excluded from the metrics. The earliest sub-tau step relative to the DP is
    reported as 'first sub-tau' to capture how far below the DP destabilisation
    sets in.
    """
    import statistics
    results = filter_by_model(load_results(resolve_files(args)), args.model)
    if not results:
        print("No result files found.")
        return

    tau_threshold = None  # determined per file via baseline * alpha

    for fp in sorted(results.keys()):
        data = results[fp]
        meta = data['metadata']
        baseline = data.get('baseline', {})
        alpha = meta.get('alpha', baseline.get('alpha', 0.9))
        baseline_acc = baseline.get('accuracy', 1.0)
        tau = alpha * baseline_acc

        print_section(f"Plateau Stability — {model_short(meta['model'])} (tau={tau:.2f})")
        rows = []
        for rd in data.get('rounds', []):
            r = rd['round']
            hn = rd['num_hard_negatives']
            dp = rd.get('degradation_point')
            sat = rd.get('hn_saturated', False)
            reg = regular_steps(rd)
            if sat:
                rows.append([r, hn, "sat.", "-", "-", "-", "-", "-", "-", "-"])
                continue
            if dp is None:
                rows.append([r, hn, "n.a.", "-", "-", "-", "-", "-", "-", "-"])
                continue
            plateau = [s for s in reg if s['num_tools'] < dp]
            n = len(plateau)
            if n == 0:
                rows.append([r, hn, dp, 0, "-", "-", "-", "-", "-", "-"])
                continue
            accs = [s['accuracy'] for s in plateau]
            subtau_steps = [s for s in plateau if s['accuracy'] < tau]
            n_subtau = len(subtau_steps)
            recoveries = 0
            sorted_plateau = sorted(plateau, key=lambda s: s['num_tools'])
            for i in range(len(sorted_plateau) - 1):
                if sorted_plateau[i]['accuracy'] < tau and sorted_plateau[i + 1]['accuracy'] >= tau:
                    recoveries += 1
            first_sub = min((s['num_tools'] for s in subtau_steps), default=None)
            first_sub_distance = (dp - first_sub) if first_sub is not None else None
            stddev = statistics.pstdev(accs) if n > 1 else 0.0
            rows.append([
                r,
                hn,
                dp,
                n,
                n_subtau,
                f"{(n_subtau / n * 100):.1f}%",
                recoveries,
                f"{min(accs):.2f}",
                f"{statistics.mean(accs):.3f}",
                f"{stddev:.3f}",
            ])

        headers = ["Round", "HN", "DP", "N_pre", "N_sub", "Sub-tau%", "Rec",
                   "MinAcc", "MeanAcc", "Std"]
        print(fmt_table(headers, rows))
        print()
        print("  Round   = Round index (HN count)")
        print("  HN      = Number of hard negatives in that round")
        print("  DP      = Degradation point (sat. = hn_saturated; n.a. = no DP found)")
        print("  N_pre   = Regular steps in pre-DP plateau (num_tools < DP)")
        print("  N_sub   = Plateau steps with accuracy < tau")
        print("  Sub-tau%= N_sub / N_pre")
        print("  Rec     = Recovery transitions (sub-tau step -> next step >= tau)")
        print("  MinAcc  = Minimum accuracy across the plateau region")
        print("  MeanAcc = Mean accuracy across the plateau region")
        print("  Std     = Population standard deviation of plateau accuracies")


# ── CLI Setup ─────────────────────────────────────────────────────────────────

def add_common_args(parser):
    parser.add_argument('--files', '-f', nargs='*', help='Result files or glob patterns (default: degbench_*.json)')
    parser.add_argument('--model', '-m', type=str, default=None, help='Filter by model name (substring match)')


def main():
    parser = argparse.ArgumentParser(
        prog='degbench-cli',
        description='DegBENCH Result CLI — Query benchmark results interactively.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  overview   Quick summary of all runs
  dp         Degradation points detail
  accuracy   Accuracy curve as text table
  errors     Error type analysis
  confusion  Hard negative confusion matrix
  tokens     Token/context utilization
  compare    Cross-model comparison
  inspect    Individual API call traces
  export     CSV/JSON export

Examples:
  uv run degbench_cli.py overview
  uv run degbench_cli.py dp --compare
  uv run degbench_cli.py accuracy --model 0.6B --round 0 --range 1:20
  uv run degbench_cli.py errors --type wrong_tool_hard_negative
  uv run degbench_cli.py compare --at-tools 10 --metric errors
  uv run degbench_cli.py inspect --model 1.7B --round 4 --tools 5 --only-errors
  uv run degbench_cli.py export --what dp --format csv
        """
    )
    sub = parser.add_subparsers(dest='command')

    # overview
    p = sub.add_parser('overview', help='Quick summary of all runs')
    add_common_args(p)

    # dp
    p = sub.add_parser('dp', help='Degradation points detail')
    add_common_args(p)
    p.add_argument('--round', '-r', type=int, default=None, help='Filter to specific round')
    p.add_argument('--compare', action='store_true', help='Side-by-side model comparison')

    # accuracy
    p = sub.add_parser('accuracy', help='Accuracy curve as text table')
    add_common_args(p)
    p.add_argument('--round', '-r', type=int, default=None, help='Filter to specific round')
    p.add_argument('--range', type=str, default=None, help='Tool range START:END (e.g. 1:50)')
    p.add_argument('--csv', action='store_true', help='Output as CSV')
    p.add_argument('--include-forward', action='store_true',
                   help='Include forward-check steps (k-window confirming the DP)')

    # errors
    p = sub.add_parser('errors', help='Error type analysis')
    add_common_args(p)
    p.add_argument('--round', '-r', type=int, default=None, help='Filter to specific round')
    p.add_argument('--type', '-t', type=str, default=None, help='Filter to specific error type')
    p.add_argument('--at-tools', type=int, default=None, help='Error distribution at specific tool count')

    # confusion
    p = sub.add_parser('confusion', help='Hard negative confusion matrix')
    add_common_args(p)

    # tokens
    p = sub.add_parser('tokens', help='Token/context utilization analysis')
    add_common_args(p)
    p.add_argument('--round', '-r', type=int, default=None, help='Filter to specific round')

    # compare
    p = sub.add_parser('compare', help='Cross-model comparison')
    p.add_argument('--files', '-f', nargs='*', help='Result files or glob patterns')
    p.add_argument('--at-tools', type=int, default=None, help='Compare at specific tool count')
    p.add_argument('--metric', choices=['accuracy', 'errors'], default='accuracy', help='Metric to compare')

    # inspect
    p = sub.add_parser('inspect', help='Individual API call traces')
    add_common_args(p)
    p.add_argument('--round', '-r', type=int, default=None, help='Round number (required)')
    p.add_argument('--tools', type=int, default=None, help='Tool count to inspect (required)')
    p.add_argument('--only-errors', action='store_true', help='Show only error calls')
    p.add_argument('--limit', type=int, default=None, help='Max results to show')

    # plateau
    p = sub.add_parser('plateau', help='Pre-DP plateau (de)stabilisation metrics')
    add_common_args(p)

    # export
    p = sub.add_parser('export', help='CSV/JSON export')
    p.add_argument('--files', '-f', nargs='*', help='Result files or glob patterns')
    p.add_argument('--format', choices=['csv', 'json'], default='csv', help='Output format')
    p.add_argument('--what', choices=['dp', 'accuracy', 'errors'], default='dp', help='What to export')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    commands = {
        'overview': cmd_overview,
        'dp': cmd_dp,
        'accuracy': cmd_accuracy,
        'errors': cmd_errors,
        'confusion': cmd_confusion,
        'tokens': cmd_tokens,
        'compare': cmd_compare,
        'inspect': cmd_inspect,
        'plateau': cmd_plateau,
        'export': cmd_export,
    }

    commands[args.command](args)


if __name__ == '__main__':
    main()
