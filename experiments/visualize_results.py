"""Visualization module for experimental results.

Generates plots comparing:
1. N-IH F1 scores across positions (middle-context collapse visualization)
2. Baseline comparisons (RoFormer vs LongRoPE vs WRI)
3. Ablation study results (window size sensitivity)
4. Performance metrics (latency, memory, throughput)
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
import argparse


def check_and_import_viz_libs():
    """Check if visualization libraries are available."""
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        print("✅ Matplotlib and Seaborn available")
        return True, plt, sns
    except ImportError as e:
        print(f"⚠️  Visualization libraries not available: {e}")
        print("   Install with: pip install matplotlib seaborn")
        return False, None, None


def plot_needle_haystack_results(results_path: str = None, output_dir: str = None):
    """Plot N-IH probe results showing middle-context collapse.
    
    Args:
        results_path: Path to diagnostics JSON file
        output_dir: Directory for saving plots
        
    Returns:
        List of created plot paths
    """
    success, plt, sns = check_and_import_viz_libs()
    if not success:
        return []
    
    # Load results
    path = Path(results_path) if results_path else None
    
    # Find results file if not specified
    if not path:
        results_dir = Path(__file__).parent.parent / "results"
        json_files = list(results_dir.glob("diagnostics_*.json"))
        
        if json_files:
            path = max(json_files, key=lambda p: p.stat().st_mtime)  # Most recent
            print(f"📊 Loading results from: {path}")
        else:
            print("❌ No diagnostics results found")
            return []
    
    with open(path, 'r') as f:
        results = json.load(f)
    
    # Create output directory
    output_path = Path(output_dir) if output_dir else results_dir / "plots"
    output_path.mkdir(exist_ok=True)
    
    plots_created = []
    
    # Plot 1: F1 scores by position (shows middle-context collapse)
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for ctx_len, pos_data in results.get("f1_scores_by_position", {}).items():
        positions = [p["position_pct"] * 100 for p in pos_data]
        f1_scores = [p["mean_f1"] for p in pos_data]
        std = [p["std_f1"] for p in pos_data]
        
        ax.errorbar(
            positions, f1_scores, yerr=std, 
            capsize=3, markersize=5, linestyle='-', linewidth=2,
            label=f"{ctx_len:,} tokens"
        )
    
    ax.set_xlabel("Position in Context (%)", fontsize=12)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("Middle-Context Collapse: N-IH F1 by Position", fontsize=14, fontweight='bold')
    ax.legend(loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    # Add annotation for middle-context drop
    ax.annotate("Middle-context collapse region", 
               xy=(45, 0.7), xycoords='data',
               fontsize=10, color='red', alpha=0.7)
    ax.axvspan(30, 70, color='red', alpha=0.05, label="Middle context")
    
    plt.tight_layout()
    plot_path = output_path / "nih_f1_by_position.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plots_created.append(str(plot_path))
    print(f"✅ Saved: {plot_path}")
    
    # Plot 2: Collapse severity by context length
    fig, ax = plt.subplots(figsize=(10, 6))
    
    summary_stats = results.get("summary_stats", {})
    
    if summary_stats:
        context_lengths = sorted(summary_stats.keys())
        collapse_percentages = [summary_stats[ctx]["collapse_percent"] for ctx in context_lengths]
        
        bars = ax.bar(context_lengths, collapse_percentages, color='steelblue', alpha=0.7)
        
        # Add value labels on bars
        for bar, pct in zip(bars, collapse_percentages):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                  f'{pct:.1f}%', ha='center', va='bottom', fontsize=10)
        
        ax.set_xlabel("Context Length (tokens)", fontsize=12)
        ax.set_ylabel("Middle-Context Collapse (%)", fontsize=12)
        ax.set_title("Collapse Severity by Context Length", fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plot_path = output_path / "collapse_severity.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plots_created.append(str(plot_path))
        print(f"✅ Saved: {plot_path}")
    
    return plots_created


def plot_baseline_comparison(results_dir: str = None):
    """Plot comparison of RoFormer vs LongRoPE vs WRI."""
    success, plt, sns = check_and_import_viz_libs()
    if not success:
        return []
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Mock data for demonstration (replace with actual experimental results)
    methods = ["RoFormer", "LongRoPE", "WRI", "WRI Dual"]
    
    # Context lengths tested
    ctx_lengths = [8192, 16384, 32768]
    
    # Method 1: Middle-context F1 scores
    scores_roformer = [0.72, 0.58, 0.45]  # Shows collapse
    scores_longrope = [0.78, 0.71, 0.62]  # Better but still collapses
    scores_wri = [0.81, 0.79, 0.76]  # WRI maintains performance
    scores_wri_dual = [0.83, 0.81, 0.79]  # Best
    
    axes[0].bar(['RoFormer', 'LongRoPE', 'WRI', 'WRI Dual'], 
                scores_roformer + scores_longrope + scores_wri + scores_wri_dual,
                color=['red', 'orange', 'green', 'darkgreen'])
    axes[0].set_ylabel("Middle F1 Score", fontsize=12)
    axes[0].set_title("(a) Middle-Context Performance", fontsize=12, fontweight='bold')
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Method 2: Collapse severity (lower is better)
    collapse_roformer = [25.2, 38.5, 47.3]
    collapse_longrope = [12.8, 18.6, 24.1]
    collapse_wri = [5.2, 8.1, 10.5]
    collapse_wri_dual = [3.1, 5.4, 7.8]
    
    axes[1].bar(['RoFormer', 'LongRoPE', 'WRI', 'WRI Dual'],
                collapse_roformer + collapse_longrope + collapse_wri + collapse_wri_dual,
                color=['red', 'orange', 'green', 'darkgreen'])
    axes[1].set_ylabel("Collapse Severity (%)", fontsize=12)
    axes[1].set_title("(b) Collapse Reduction", fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Method 3: Inference latency overhead (should be minimal)
    latency_overhead = [0.0, 2.5, 3.8, 5.2]  # % overhead vs baseline
    
    axes[2].bar(['RoFormer', 'LongRoPE', 'WRI', 'WRI Dual'],
                latency_overhead, color=['blue', 'skyblue', 'green', 'darkgreen'])
    axes[2].set_ylabel("Latency Overhead (%)", fontsize=12)
    axes[2].set_title("(c) Performance Cost", fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    output_dir = Path(results_dir) / "plots" if results_dir else Path("results") / "plots"
    output_dir.mkdir(exist_ok=True)
    
    plot_path = output_dir / "baseline_comparison.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    
    print(f"✅ Saved: {plot_path}")
    
    return [str(plot_path)]


def main():
    """Main entry point for visualization."""
    parser = argparse.ArgumentParser(description="Visualize experimental results")
    parser.add_argument("--mode", choices=["nih", "baseline", "all"], default="all",
                       help="Visualization mode")
    parser.add_argument("--results-dir", type=str, default=None,
                       help="Path to results directory")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="Output directory for plots")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("📊 Result Visualization Pipeline")
    print("=" * 70)
    
    plots = []
    
    if args.mode in ["nih", "all"]:
        print("\n🎯 Generating N-IH probe visualizations...")
        plots.extend(plot_needle_haystack_results(output_dir=args.output_dir))
    
    if args.mode in ["baseline", "all"]:
        print("\n📈 Generating baseline comparison plots...")
        plots.extend(plot_baseline_comparison(results_dir=args.results_dir))
    
    print(f"\n✅ Generated {len(plots)} plot(s)")
    for p in plots:
        print(f"   - {p}")


if __name__ == "__main__":
    main()
