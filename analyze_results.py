"""
DegBENCH Result Analysis and Visualization

Generates plots and reports from DegBENCH benchmark results (degbench_*.json).
Supports accuracy-based forward method output format.
"""

import json
import glob
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import Counter


def load_results(filepaths):
    """Load result files and return dict of filepath -> data."""
    results = {}
    for fp in filepaths:
        try:
            with open(fp, 'r') as f:
                data = json.load(f)
            results[fp] = data
            model = data.get('metadata', {}).get('model', 'unknown')
            print(f"  Loaded: {Path(fp).name} ({model})")
        except Exception as e:
            print(f"  Error: {fp}: {e}")
    return results


# ===== PLOT 1: ACCURACY CURVES =====

def plot_accuracy_curves(data, model_name, output_dir):
    """Plot accuracy vs tool count for each round (HN configuration)."""
    baseline = data.get('baseline', {})
    tau = baseline.get('threshold_tau', 0)
    baseline_acc = baseline.get('accuracy', 0)
    rounds = data.get('rounds', [])

    if not rounds:
        return

    fig, ax = plt.subplots(figsize=(14, 7))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(rounds)))

    for i, rd in enumerate(rounds):
        curve = rd.get('accuracy_curve', [])
        if not curve:
            continue

        # Only regular steps (not forward checks) for the main curve
        regular = [s for s in curve if not s.get('is_forward_check', False)]
        if not regular:
            continue

        tools = [s['num_tools'] for s in regular]
        accs = [s['accuracy'] for s in regular]

        dp = rd.get('degradation_point')
        saturated = rd.get('hn_saturated', False)
        label = f"Round {rd['round']} ({rd['num_hard_negatives']} HN)"
        if saturated:
            sat_acc = rd.get('hn_saturation_accuracy')
            if sat_acc is not None:
                label += f" | saturated (Acc@min={sat_acc:.2f})"
            else:
                label += " | saturated"
        elif dp is not None:
            label += f" | DP={dp}"

        ax.plot(tools, accs, marker='.', markersize=3, linewidth=1.5,
                color=colors[i], label=label, alpha=0.85)

        # Mark DP with vertical line (only for confirmed, non-saturated DPs)
        if dp is not None and not saturated:
            ax.axvline(x=dp, color=colors[i], linestyle=':', alpha=0.4,
                       linewidth=1)

    # Threshold line
    if tau > 0:
        ax.axhline(y=tau, color='red', linestyle='--', linewidth=1.5,
                   label=f'Threshold tau={tau:.3f}', alpha=0.7)

    # Baseline line
    if baseline_acc > 0:
        ax.axhline(y=baseline_acc, color='green', linestyle='--',
                   linewidth=1, label=f'Baseline={baseline_acc:.2f}', alpha=0.5)

    ax.set_xlabel('Number of Tools', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(f'Tool-Calling Accuracy Degradation: {model_name}',
                 fontsize=14, fontweight='bold')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='lower left', fontsize=9)
    ax.grid(True, alpha=0.3)

    model_safe = model_name.replace(":", "_").replace("/", "_")
    outfile = output_dir / f"accuracy_curves_{model_safe}.png"
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Plot: {outfile}")


# ===== PLOT 2: DEGRADATION POINT COMPARISON =====

def plot_dp_comparison(all_results, output_dir):
    """Bar chart comparing DPs across models and HN counts."""
    models = {}
    saturated_cells = {}
    for fp, data in all_results.items():
        model = data['metadata']['model']
        if model not in models:
            models[model] = {}
            saturated_cells[model] = set()
        for rd in data['rounds']:
            hn = rd['num_hard_negatives']
            dp = rd.get('degradation_point')
            # Keep the first occurrence per model+hn
            if hn not in models[model]:
                models[model][hn] = dp
                if rd.get('hn_saturated'):
                    saturated_cells[model].add(hn)

    if not models:
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    model_names = sorted(models.keys())
    all_hns = sorted(set(hn for m in models.values() for hn in m.keys()))

    x = np.arange(len(all_hns))
    width = 0.8 / max(len(model_names), 1)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(model_names), 1)))

    for i, model in enumerate(model_names):
        dps = []
        for hn in all_hns:
            dp = models[model].get(hn)
            dps.append(dp if dp is not None else 0)

        offset = (i - len(model_names) / 2 + 0.5) * width
        bars = ax.bar(x + offset, dps, width, label=model,
                      color=colors[i], alpha=0.8)

        for bar, dp_val, hn in zip(bars, dps, all_hns):
            if hn in saturated_cells.get(model, set()):
                # HN-saturated: no DP defined, annotate explicitly.
                ax.text(bar.get_x() + bar.get_width() / 2.,
                        1.0,
                        "sat.", ha='center', va='bottom', fontsize=8,
                        color='red', fontweight='bold')
            elif dp_val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2.,
                        bar.get_height() + 5,
                        str(dp_val), ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Number of Hard Negatives', fontsize=12)
    ax.set_ylabel('Degradation Point (# Tools)', fontsize=12)
    ax.set_title('Degradation Points Comparison', fontsize=14,
                 fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([str(hn) for hn in all_hns])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    outfile = output_dir / "degradation_points_comparison.png"
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Plot: {outfile}")


# ===== PLOT 3: ERROR TYPE DISTRIBUTION =====

def plot_error_distribution(data, model_name, output_dir):
    """Stacked area plot of error types across tool counts per round."""
    rounds = data.get('rounds', [])
    if not rounds:
        return

    error_colors = {
        'correct': '#2ecc71',
        'wrong_tool': '#e74c3c',
        'wrong_tool_hard_negative': '#c0392b',
        'wrong_params': '#e67e22',
        'missing_params': '#f39c12',
        'no_tool_call': '#9b59b6',
        'parse_error': '#3498db',
        'context_overflow': '#95a5a6'
    }

    for rd in rounds:
        curve = rd.get('accuracy_curve', [])
        if not curve:
            continue

        regular = [s for s in curve if not s.get('is_forward_check', False)]
        if not regular:
            continue

        tool_counts = []
        error_data = {etype: [] for etype in error_colors}

        for step in regular:
            tool_counts.append(step['num_tools'])
            counts = Counter(
                ir.get('error_type', 'unknown')
                for ir in step.get('individual_results', [])
            )
            total = step['num_total']
            for etype in error_data:
                proportion = counts.get(etype, 0) / total if total > 0 else 0
                error_data[etype].append(proportion)

        fig, ax = plt.subplots(figsize=(14, 6))

        bottom = np.zeros(len(tool_counts))
        for etype, vals in error_data.items():
            vals_arr = np.array(vals)
            if vals_arr.sum() > 0:
                ax.fill_between(tool_counts, bottom, bottom + vals_arr,
                                alpha=0.7, label=etype,
                                color=error_colors.get(etype, '#777'))
                bottom += vals_arr

        ax.set_xlabel('Number of Tools', fontsize=12)
        ax.set_ylabel('Proportion', fontsize=12)
        ax.set_title(
            f'Error Type Distribution: {model_name} '
            f'(Round {rd["round"]}, {rd["num_hard_negatives"]} HN)',
            fontsize=13, fontweight='bold'
        )
        ax.set_ylim(0, 1.05)
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)

        model_safe = model_name.replace(":", "_").replace("/", "_")
        outfile = (output_dir /
                   f"error_distribution_{model_safe}_round{rd['round']}.png")
        plt.tight_layout()
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Plot: {outfile}")


# ===== PLOT 4: DP CONFIRMATION (with forward checks) =====

def plot_dp_confirmation(data, model_name, output_dir):
    """
    Per-model figure showing the DP-confirmation evidence per round.

    Visualizes regular accuracy steps AND the k forward-check steps that
    formally confirm the Degradation Point (Acc < tau at t=DP and at all
    k subsequent steps). Designed to make the operational DP definition
    visually verifiable: the user can see the drop AND the sustained
    sub-tau region.

    Layout: one subplot per round, regular steps as solid line with circle
    markers, forward checks as dashed line with X markers (same color as
    round). DP marked by vertical line; k-window shaded via axvspan.
    """
    baseline = data.get('baseline', {})
    tau = baseline.get('threshold_tau', 0)
    baseline_acc = baseline.get('accuracy', 0)
    rounds = data.get('rounds', [])
    k = data.get('metadata', {}).get('forward_check_count', 0)

    if not rounds:
        return

    n = len(rounds)
    cols = 2 if n > 1 else 1
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(8 * cols, 4.2 * rows_n),
                             squeeze=False)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, n))

    for i, rd in enumerate(rounds):
        ax = axes[i // cols][i % cols]
        curve = rd.get('accuracy_curve', [])
        regular = [s for s in curve if not s.get('is_forward_check', False)]
        color = colors[i]

        # Group forward-check steps with their triggering regular step.
        # A trigger is the regular step immediately preceding a contiguous
        # block of forward-check steps. Each group is either CONFIRMED
        # (trigger.num_tools == DP) or RECOVERED.
        groups = []
        current_fwd = []
        last_regular = None
        for s in curve:
            if s.get('is_forward_check', False):
                current_fwd.append(s)
            else:
                if current_fwd and last_regular is not None:
                    groups.append((last_regular, current_fwd))
                    current_fwd = []
                last_regular = s
        if current_fwd and last_regular is not None:
            groups.append((last_regular, current_fwd))

        dp = rd.get('degradation_point')
        sat = rd.get('hn_saturated', False)

        confirmed_fwd = []
        recovered_triggers = []
        for trigger, fwds in groups:
            if dp is not None and not sat and trigger['num_tools'] == dp:
                confirmed_fwd = fwds
            else:
                recovered_triggers.append(trigger)

        if regular:
            ax.plot([s['num_tools'] for s in regular],
                    [s['accuracy'] for s in regular],
                    marker='o', markersize=4, linewidth=1.6,
                    color=color, label='Regular steps', alpha=0.9)

        if recovered_triggers:
            ax.plot([s['num_tools'] for s in recovered_triggers],
                    [s['accuracy'] for s in recovered_triggers],
                    marker='X', markersize=10, linestyle='None',
                    color='green',
                    label='Forward check triggered (recovered)',
                    markeredgecolor='black', markeredgewidth=0.6,
                    alpha=0.95, zorder=5)

        if confirmed_fwd:
            ax.plot([s['num_tools'] for s in confirmed_fwd],
                    [s['accuracy'] for s in confirmed_fwd],
                    marker='X', markersize=10, linewidth=1.2,
                    linestyle='--', color='red',
                    label=f'Forward checks confirming DP (k={k})',
                    markeredgecolor='black', markeredgewidth=0.6,
                    alpha=0.95, zorder=6)

        if dp is not None and not sat:
            # Confirmation window: from DP up to and including DP+k
            ax.axvspan(dp, dp + k, color=color, alpha=0.12,
                       label=f'k-confirmation window [{dp},{dp + k}]')
            ax.axvline(x=dp, color='red', linestyle='-', linewidth=1.4,
                       alpha=0.85, label=f'DP = {dp}')

        if tau > 0:
            ax.axhline(y=tau, color='red', linestyle='--', linewidth=1.2,
                       alpha=0.7, label=f'tau = {tau:.3f}')
        if baseline_acc > 0:
            ax.axhline(y=baseline_acc, color='green', linestyle=':',
                       linewidth=1, alpha=0.6,
                       label=f'baseline = {baseline_acc:.2f}')

        # Title with round status
        status_bits = [f"Round {rd['round']}",
                       f"{rd['num_hard_negatives']} HN"]
        if sat:
            sat_acc = rd.get('hn_saturation_accuracy')
            status_bits.append(
                f"hn_saturated@{sat_acc:.2f}" if sat_acc is not None
                else "hn_saturated"
            )
        elif dp is not None:
            reason = rd.get('failure_reason') or 'accuracy_below_threshold'
            status_bits.append(f"DP={dp} ({reason})")
        else:
            status_bits.append("no DP")

        ax.set_title(" | ".join(status_bits), fontsize=11,
                     fontweight='bold')
        ax.set_xlabel('Number of Tools', fontsize=10)
        ax.set_ylabel('Accuracy', fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower left', fontsize=8)

    # Hide unused subplots
    for j in range(n, rows_n * cols):
        axes[j // cols][j % cols].axis('off')

    fig.suptitle(
        f'DP Confirmation with Forward Checks: {model_name}',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    model_safe = model_name.replace(":", "_").replace("/", "_")
    outfile = output_dir / f"dp_confirmation_{model_safe}.png"
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Plot: {outfile}")


# ===== PLOT 5: MULTI-MODEL ACCURACY OVERLAY =====

def plot_multimodel_overlay(all_results, output_dir):
    """Overlay accuracy curves of different models at same HN level."""
    # Group by model
    model_data = {}
    for fp, data in all_results.items():
        model = data['metadata']['model']
        if model not in model_data:
            model_data[model] = data

    if len(model_data) < 2:
        return

    # Find common HN counts
    all_hns = set()
    for data in model_data.values():
        for rd in data['rounds']:
            all_hns.add(rd['num_hard_negatives'])

    colors = plt.cm.tab10(np.linspace(0, 1, len(model_data)))

    for hn in sorted(all_hns):
        fig, ax = plt.subplots(figsize=(14, 7))

        for i, (model, data) in enumerate(sorted(model_data.items())):
            tau = data.get('baseline', {}).get('threshold_tau', 0)

            for rd in data['rounds']:
                if rd['num_hard_negatives'] != hn:
                    continue

                curve = rd.get('accuracy_curve', [])
                regular = [s for s in curve
                           if not s.get('is_forward_check', False)]
                if not regular:
                    continue

                tools = [s['num_tools'] for s in regular]
                accs = [s['accuracy'] for s in regular]
                dp = rd.get('degradation_point')
                saturated = rd.get('hn_saturated', False)

                label = f"{model}"
                if saturated:
                    sat_acc = rd.get('hn_saturation_accuracy')
                    if sat_acc is not None:
                        label += f" (saturated, Acc@min={sat_acc:.2f})"
                    else:
                        label += " (saturated)"
                elif dp is not None:
                    label += f" (DP={dp})"

                ax.plot(tools, accs, marker='.', markersize=2,
                        linewidth=1.5, color=colors[i], label=label,
                        alpha=0.8)

                if dp is not None and not saturated:
                    ax.axvline(x=dp, color=colors[i], linestyle=':',
                               alpha=0.4)

        ax.set_xlabel('Number of Tools', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title(f'Model Comparison at {hn} Hard Negatives',
                     fontsize=14, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc='lower left', fontsize=9)
        ax.grid(True, alpha=0.3)

        outfile = output_dir / f"model_comparison_{hn}hn.png"
        plt.tight_layout()
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Plot: {outfile}")


# ===== TEXT REPORT =====

def generate_report(all_results, output_dir):
    """Generate comprehensive text report."""
    outfile = output_dir / "analysis_report.txt"

    with open(outfile, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("DegBENCH ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Result files analyzed: {len(all_results)}\n")
        f.write("=" * 80 + "\n\n")

        for fp, data in all_results.items():
            meta = data['metadata']
            baseline = data.get('baseline', {})

            f.write(f"{'=' * 80}\n")
            f.write(f"MODEL: {meta['model']}\n")
            f.write(f"{'=' * 80}\n")
            f.write(f"File:               {Path(fp).name}\n")
            f.write(f"Method:             {meta['method']}\n")
            f.write(f"Target Tool:        {meta['target_tool']}\n")
            f.write(f"Query:              {meta['query']}\n")
            f.write(f"Tools Increment:    {meta['tools_increment']}\n")
            f.write(f"Repetitions/Step:   {meta['repetitions_per_step']}\n")
            f.write(f"Forward Check (k):  {meta['forward_check_count']}\n")
            f.write(f"Alpha:              {meta['alpha']}\n")
            f.write(f"Available Tools:    {meta['total_available_tools']}\n")
            f.write(f"Hard Negatives:     "
                    f"{meta['num_hard_negatives_available']}\n")
            f.write(f"Total API Calls:    "
                    f"{meta.get('total_api_calls', 'N/A')}\n")
            f.write(f"Total Time:         "
                    f"{meta.get('total_elapsed_seconds', 'N/A')}s\n")
            f.write("\n")

            # Baseline
            f.write("BASELINE\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Accuracy:    {baseline.get('accuracy', 'N/A')}\n")
            f.write(f"  Alpha:       {baseline.get('alpha', 'N/A')}\n")
            f.write(f"  Threshold:   {baseline.get('threshold_tau', 'N/A')}\n")
            f.write("\n")

            # Degradation Points table
            f.write("DEGRADATION POINTS\n")
            f.write("-" * 70 + "\n")
            header = (f"{'Round':>6} | {'HN':>3} | {'DP (tools)':>10} | "
                      f"{'Reason':>28} | {'vs R0':>12}\n")
            f.write(header)
            f.write("-" * 70 + "\n")

            baseline_dp = None
            for rd in data['rounds']:
                dp = rd.get('degradation_point')
                hn = rd['num_hard_negatives']
                reason = rd.get('failure_reason') or '-'
                saturated = rd.get('hn_saturated', False)

                if rd['round'] == 0 and dp is not None:
                    baseline_dp = dp

                change_str = ""
                if baseline_dp and dp is not None and rd['round'] > 0:
                    change = dp - baseline_dp
                    pct = (change / baseline_dp) * 100
                    change_str = f"{change:+d} ({pct:+.1f}%)"

                if saturated:
                    sat_acc = rd.get('hn_saturation_accuracy')
                    if sat_acc is not None:
                        dp_str = f"sat.@{sat_acc:.2f}"
                    else:
                        dp_str = "sat."
                else:
                    dp_str = str(dp) if dp is not None else "N/A"
                f.write(f"{rd['round']:>6} | {hn:>3} | {dp_str:>10} | "
                        f"{reason:>28} | {change_str:>12}\n")

            f.write("\n")

            # Error type summary
            f.write("ERROR TYPE SUMMARY\n")
            f.write("-" * 50 + "\n")

            all_errors = Counter()
            total_calls = 0
            for rd in data['rounds']:
                for step in rd.get('accuracy_curve', []):
                    for ir in step.get('individual_results', []):
                        all_errors[ir.get('error_type', 'unknown')] += 1
                        total_calls += 1

            # Add baseline calls
            for ir in baseline.get('individual_results', []):
                all_errors[ir.get('error_type', 'unknown')] += 1
                total_calls += 1

            if total_calls > 0:
                for etype, count in all_errors.most_common():
                    pct = (count / total_calls) * 100
                    f.write(f"  {etype:>30}: "
                            f"{count:>6} ({pct:5.1f}%)\n")
                f.write(f"  {'TOTAL':>30}: {total_calls:>6}\n")

            # Hard negative confusion
            hn_confusion = Counter()
            for rd in data['rounds']:
                for step in rd.get('accuracy_curve', []):
                    for ir in step.get('individual_results', []):
                        if ir.get('error_type') == 'wrong_tool_hard_negative':
                            hn_confusion[ir.get('called_tool', '?')] += 1

            if hn_confusion:
                f.write("\nHARD NEGATIVE CONFUSION\n")
                f.write("-" * 50 + "\n")
                for tool, count in hn_confusion.most_common():
                    f.write(f"  {tool:>40}: {count:>4}x\n")

            f.write("\n\n")

        f.write("=" * 80 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 80 + "\n")

    print(f"  Report: {outfile}")


# ===== MAIN =====

def main():
    parser = argparse.ArgumentParser(
        description='DegBENCH Result Analysis and Visualization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run analyze_results.py
  uv run analyze_results.py --files degbench_qwen3_0.6b_*.json
  uv run analyze_results.py --output-dir ./my_analysis
        """
    )
    parser.add_argument(
        '--files', '-f', nargs='*',
        help='Result files to analyze (default: all degbench_*.json)'
    )
    parser.add_argument(
        '--output-dir', '-o', type=str, default='analysis_output',
        help='Output directory (default: analysis_output)'
    )
    args = parser.parse_args()

    # Find files
    if args.files:
        files = args.files
    else:
        files = sorted(glob.glob("degbench_*.json"))

    if not files:
        print("No result files found!")
        print("Run the benchmark first, or specify files with --files.")
        print("Expected pattern: degbench_*.json")
        return

    print(f"\nLoading {len(files)} result file(s)...")
    results = load_results(files)

    if not results:
        print("No valid result files loaded.")
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print(f"\nGenerating analysis in {output_dir}/\n")

    # Per-model plots
    for fp, data in results.items():
        model = data['metadata']['model']
        print(f"--- {model} ---")
        plot_accuracy_curves(data, model, output_dir)
        plot_dp_confirmation(data, model, output_dir)
        plot_error_distribution(data, model, output_dir)

    # Cross-model comparison (only if multiple models)
    unique_models = set(d['metadata']['model'] for d in results.values())
    if len(unique_models) > 1:
        print(f"\n--- Cross-model comparison ---")
        plot_dp_comparison(results, output_dir)
        plot_multimodel_overlay(results, output_dir)

    # Text report
    print(f"\n--- Report ---")
    generate_report(results, output_dir)

    print(f"\nAnalysis complete. Output: {output_dir}/")


if __name__ == "__main__":
    main()
