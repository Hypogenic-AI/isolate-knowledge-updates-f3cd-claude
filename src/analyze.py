"""
Analysis and visualization of experiment results.
Generates plots and statistical summaries for REPORT.md.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True, parents=True)

def load_results():
    with open(RESULTS_DIR / "experiment_results.json") as f:
        return json.load(f)

def plot_summary_comparison(results):
    """Main comparison plot: Edit success vs. side effects for all methods."""
    methods = []
    edit_success = []
    neighbor_acc = []
    broad_acc = []
    perplexity = []
    prob_5 = []

    baseline_ppl = results.get("baseline", {}).get("perplexity", 1)
    baseline_neigh = results.get("baseline", {}).get("neighbor_accuracy", 1)
    baseline_broad = results.get("baseline", {}).get("broad_accuracy", 1)

    for key, res in results.items():
        if key == "metadata":
            continue
        method_name = res.get("method", key)
        methods.append(method_name)
        target = res.get("target", {})
        edit_success.append(1 if target.get("edit_success", False) else 0)
        prob_5.append(target.get("prob_target", 0))
        neighbor_acc.append(res.get("neighbor_accuracy", 0))
        broad_acc.append(res.get("broad_accuracy", 0))
        perplexity.append(res.get("perplexity", 0))

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Isolating Knowledge Updates: Edit Success vs Side Effects", fontsize=14, fontweight='bold')

    x = np.arange(len(methods))
    colors = ['#2ecc71' if s else '#e74c3c' for s in edit_success]

    # Plot 1: P(target=5) for each method
    ax1 = axes[0, 0]
    bars = ax1.bar(x, prob_5, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax1.set_ylabel("P('5' | '2+2=')")
    ax1.set_title("Edit Success: Probability of Target Answer")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=45, ha='right', fontsize=8)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='50% threshold')
    ax1.legend()

    # Plot 2: Neighbor arithmetic accuracy
    ax2 = axes[0, 1]
    ax2.bar(x, neighbor_acc, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax2.axhline(y=baseline_neigh, color='blue', linestyle='--', alpha=0.7, label=f'Baseline ({baseline_neigh:.1%})')
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Side Effect: Neighbor Arithmetic Accuracy")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=45, ha='right', fontsize=8)
    ax2.legend()

    # Plot 3: Broader arithmetic accuracy
    ax3 = axes[1, 0]
    ax3.bar(x, broad_acc, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax3.axhline(y=baseline_broad, color='blue', linestyle='--', alpha=0.7, label=f'Baseline ({baseline_broad:.1%})')
    ax3.set_ylabel("Accuracy")
    ax3.set_title("Side Effect: Broader Arithmetic Accuracy")
    ax3.set_xticks(x)
    ax3.set_xticklabels(methods, rotation=45, ha='right', fontsize=8)
    ax3.legend()

    # Plot 4: Perplexity change
    ax4 = axes[1, 1]
    ppl_change = [p / baseline_ppl for p in perplexity]
    ppl_colors = ['#2ecc71' if 0.95 <= p <= 1.05 else '#e74c3c' for p in ppl_change]
    ax4.bar(x, ppl_change, color=ppl_colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax4.axhline(y=1.0, color='blue', linestyle='--', alpha=0.7, label='Baseline (1.0)')
    ax4.set_ylabel("Perplexity Ratio (edited/baseline)")
    ax4.set_title("Side Effect: General Text Perplexity")
    ax4.set_xticks(x)
    ax4.set_xticklabels(methods, rotation=45, ha='right', fontsize=8)
    ax4.legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "summary_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {PLOTS_DIR / 'summary_comparison.png'}")


def plot_tradeoff_scatter(results):
    """Scatter plot: Edit efficacy vs. arithmetic preservation."""
    baseline_neigh = results.get("baseline", {}).get("neighbor_accuracy", 0)

    fig, ax = plt.subplots(figsize=(10, 8))

    for key, res in results.items():
        if key == "metadata" or key == "baseline":
            continue
        method = res.get("method", key)
        target = res.get("target", {})
        prob_5 = target.get("prob_target", 0)
        neigh_acc = res.get("neighbor_accuracy", 0)

        # Color by method type
        if "FT_" in method:
            color, marker = '#e74c3c', 'o'
        elif "LoRA" in method:
            color, marker = '#3498db', 's'
        elif "FTL" in method:
            color, marker = '#f39c12', 'D'
        elif "MLP" in method:
            color, marker = '#9b59b6', '^'
        elif "Multi" in method:
            color, marker = '#1abc9c', 'v'
        elif "Rank1" in method:
            color, marker = '#e67e22', 'P'
        else:
            color, marker = '#95a5a6', 'x'

        ax.scatter(prob_5, neigh_acc, c=color, marker=marker, s=150, label=method,
                   edgecolors='black', linewidth=0.5, zorder=5)

    # Add baseline reference
    ax.axhline(y=baseline_neigh, color='blue', linestyle='--', alpha=0.5, label=f'Baseline neighbor acc')
    ax.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='50% edit threshold')

    # Ideal region
    ax.fill_between([0.5, 1.0], baseline_neigh * 0.9, 1.0, alpha=0.1, color='green', label='Ideal region')

    ax.set_xlabel("P('5' | '2+2=') — Edit Efficacy", fontsize=12)
    ax.set_ylabel("Neighbor Arithmetic Accuracy — Specificity", fontsize=12)
    ax.set_title("Trade-off: Edit Success vs. Arithmetic Preservation", fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "tradeoff_scatter.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {PLOTS_DIR / 'tradeoff_scatter.png'}")


def plot_isolation_score(results):
    """Plot the isolation score: edit_success * (1 - |arithmetic_delta|)."""
    baseline_neigh = results.get("baseline", {}).get("neighbor_accuracy", 0)
    baseline_broad = results.get("baseline", {}).get("broad_accuracy", 0)

    methods = []
    isolation_scores = []
    edit_probs = []
    arith_deltas = []

    for key, res in results.items():
        if key == "metadata" or key == "baseline":
            continue
        method = res.get("method", key)
        target = res.get("target", {})
        prob_5 = target.get("prob_target", 0)
        neigh_acc = res.get("neighbor_accuracy", 0)
        broad_acc = res.get("broad_accuracy", 0)

        # Arithmetic delta (average of neighbor and broad changes)
        neigh_delta = abs(neigh_acc - baseline_neigh)
        broad_delta = abs(broad_acc - baseline_broad)
        avg_delta = (neigh_delta + broad_delta) / 2

        isolation = prob_5 * max(0, 1 - avg_delta)

        methods.append(method)
        isolation_scores.append(isolation)
        edit_probs.append(prob_5)
        arith_deltas.append(avg_delta)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(methods))
    colors = plt.cm.RdYlGn(np.array(isolation_scores))

    bars = ax.bar(x, isolation_scores, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel("Isolation Score\n(Edit Success × Arithmetic Preservation)", fontsize=11)
    ax.set_title("Isolation Score: Can We Edit Without Side Effects?", fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar, score in zip(bars, isolation_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{score:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "isolation_score.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {PLOTS_DIR / 'isolation_score.png'}")


def plot_training_losses(results):
    """Plot training loss curves for methods that have them."""
    fig, ax = plt.subplots(figsize=(12, 6))

    for key, res in results.items():
        if key == "metadata" or key == "baseline":
            continue
        losses = res.get("losses", [])
        if not losses:
            continue
        method = res.get("method", key)
        ax.plot(losses, label=method, alpha=0.8)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Curves")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "training_losses.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {PLOTS_DIR / 'training_losses.png'}")


def plot_weight_changes(results):
    """Plot weight change magnitudes across methods."""
    methods = []
    relative_changes = []

    for key, res in results.items():
        if key == "metadata" or key == "baseline":
            continue
        wc = res.get("weight_changes", {})
        if wc:
            methods.append(res.get("method", key))
            relative_changes.append(wc.get("relative_change", 0))

    if not methods:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(methods))
    ax.bar(x, relative_changes, color='steelblue', edgecolor='black', linewidth=0.5)
    ax.set_ylabel("Relative Weight Change (||ΔW|| / ||W||)")
    ax.set_title("Weight Perturbation Magnitude by Method")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
    ax.set_yscale('log')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "weight_changes.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {PLOTS_DIR / 'weight_changes.png'}")


def plot_per_problem_heatmap(results):
    """Heatmap of correctness per arithmetic problem per method."""
    # Collect all methods and their neighbor results
    methods = []
    problem_names = []
    correctness_matrix = []

    for key, res in results.items():
        if key == "metadata":
            continue
        method = res.get("method", key)
        neigh = res.get("neighbor_details", [])
        if not neigh:
            continue
        methods.append(method)
        if not problem_names:
            problem_names = [p["prompt"] for p in neigh]
        correctness_matrix.append([1 if p["correct"] else 0 for p in neigh])

    if not methods or not correctness_matrix:
        return

    fig, ax = plt.subplots(figsize=(14, max(6, len(methods) * 0.5)))
    data = np.array(correctness_matrix)
    sns.heatmap(data, xticklabels=problem_names, yticklabels=methods,
                cmap='RdYlGn', vmin=0, vmax=1, center=0.5,
                linewidths=0.5, ax=ax, cbar_kws={'label': 'Correct (1) / Wrong (0)'})
    ax.set_title("Per-Problem Correctness Heatmap (Neighbor Arithmetic)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Arithmetic Problem")
    ax.set_ylabel("Method")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "correctness_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {PLOTS_DIR / 'correctness_heatmap.png'}")


def generate_summary_stats(results):
    """Generate summary statistics for the report."""
    baseline = results.get("baseline", {})
    baseline_neigh = baseline.get("neighbor_accuracy", 0)
    baseline_broad = baseline.get("broad_accuracy", 0)
    baseline_ppl = baseline.get("perplexity", 0)

    summary = {
        "baseline": {
            "neighbor_accuracy": baseline_neigh,
            "broad_accuracy": baseline_broad,
            "perplexity": baseline_ppl,
            "prob_4": baseline.get("target", {}).get("prob_original", 0),
            "prob_5": baseline.get("target", {}).get("prob_target", 0),
        },
        "methods": {}
    }

    best_isolation = {"method": None, "score": -1}
    best_edit = {"method": None, "prob": -1}
    least_side_effects = {"method": None, "delta": float('inf')}

    for key, res in results.items():
        if key == "metadata" or key == "baseline":
            continue
        method = res.get("method", key)
        target = res.get("target", {})
        prob_5 = target.get("prob_target", 0)
        neigh_acc = res.get("neighbor_accuracy", 0)
        broad_acc = res.get("broad_accuracy", 0)
        ppl = res.get("perplexity", 0)

        neigh_delta = abs(neigh_acc - baseline_neigh)
        broad_delta = abs(broad_acc - baseline_broad)
        avg_delta = (neigh_delta + broad_delta) / 2
        isolation = prob_5 * max(0, 1 - avg_delta)
        ppl_ratio = ppl / baseline_ppl if baseline_ppl > 0 else 0

        summary["methods"][method] = {
            "edit_success": target.get("edit_success", False),
            "prob_5": prob_5,
            "prob_4": target.get("prob_original", 0),
            "neighbor_accuracy": neigh_acc,
            "broad_accuracy": broad_acc,
            "perplexity": ppl,
            "perplexity_ratio": ppl_ratio,
            "neighbor_delta": neigh_delta,
            "broad_delta": broad_delta,
            "isolation_score": isolation,
        }

        if isolation > best_isolation["score"]:
            best_isolation = {"method": method, "score": isolation}
        if prob_5 > best_edit["prob"]:
            best_edit = {"method": method, "prob": prob_5}
        if prob_5 > 0.1 and avg_delta < least_side_effects["delta"]:
            least_side_effects = {"method": method, "delta": avg_delta}

    summary["best_isolation"] = best_isolation
    summary["best_edit"] = best_edit
    summary["least_side_effects_with_edit"] = least_side_effects

    with open(RESULTS_DIR / "summary_stats.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSaved summary stats to {RESULTS_DIR / 'summary_stats.json'}")

    # Print key findings
    print("\n" + "="*60)
    print("KEY FINDINGS")
    print("="*60)
    print(f"Best edit success: {best_edit['method']} (P(5)={best_edit['prob']:.4f})")
    print(f"Best isolation: {best_isolation['method']} (score={best_isolation['score']:.4f})")
    if least_side_effects['method']:
        print(f"Least side effects (with edit): {least_side_effects['method']} (delta={least_side_effects['delta']:.4f})")
    else:
        print("No method achieved significant edit with low side effects")

    return summary


def main():
    print("Loading results...")
    results = load_results()
    print(f"Found {len(results) - 1} methods (+ metadata)")

    print("\nGenerating plots...")
    plot_summary_comparison(results)
    plot_tradeoff_scatter(results)
    plot_isolation_score(results)
    plot_training_losses(results)
    plot_weight_changes(results)
    plot_per_problem_heatmap(results)

    print("\nGenerating summary statistics...")
    summary = generate_summary_stats(results)

    print("\nAll analysis complete!")
    return summary


if __name__ == "__main__":
    main()
