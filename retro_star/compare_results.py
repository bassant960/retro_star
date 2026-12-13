"""
Side-by-Side Comparison Script: Morgan Baseline (Exp A) vs. GINE Value Network (Exp B).

Generates:
  1. comparison_summary.csv     - Aggregate table comparing all primary & secondary metrics
  2. per_target_comparison.csv  - Target-by-target paired comparison across all 190 targets
  3. comparison_plots.png       - 4-panel visual comparison (Success Rate, Iterations, Time, Cost/Length)
  4. training_curves.png        - Loss curves from `training_history.csv` (if provided)
"""

import argparse
import csv
import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_per_target_csv(csv_path: str) -> List[Dict[str, str]]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing evaluation CSV: {csv_path}")
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description="Compare Morgan Baseline vs. GINE Retro* Results")
    parser.add_argument(
        "--morgan_dir",
        type=str,
        default="/kaggle/working/retro_star_experiments/eval_morgan",
        help="Directory containing Morgan evaluation outputs",
    )
    parser.add_argument(
        "--gine_dir",
        type=str,
        default="/kaggle/working/retro_star_experiments/eval_gine",
        help="Directory containing GINE evaluation outputs",
    )
    parser.add_argument(
        "--history_csv",
        type=str,
        default=None,
        help="Optional path to GINE training_history.csv to plot training curves",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/kaggle/working/retro_star_experiments/comparison",
        help="Directory to write comparison tables and plots",
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.morgan_dir, "summary_metrics.json"), "r", encoding="utf-8") as f:
        morgan_sum = json.load(f)
    with open(os.path.join(args.gine_dir, "summary_metrics.json"), "r", encoding="utf-8") as f:
        gine_sum = json.load(f)

    morgan_rows = load_per_target_csv(os.path.join(args.morgan_dir, "per_target_results.csv"))
    gine_rows = load_per_target_csv(os.path.join(args.gine_dir, "per_target_results.csv"))

    if len(morgan_rows) != len(gine_rows):
        raise ValueError(f"Target count mismatch: Morgan={len(morgan_rows)} vs GINE={len(gine_rows)}")

    # 1. Per-target paired comparison
    paired_rows = []
    both_solved_iter_m, both_solved_iter_g = [], []
    both_solved_cost_m, both_solved_cost_g = [], []
    both_solved_len_m, both_solved_len_g = [], []
    gine_only_solved = 0
    morgan_only_solved = 0
    both_solved = 0
    neither_solved = 0

    for mr, gr in zip(morgan_rows, gine_rows):
        assert mr["target_smiles"] == gr["target_smiles"], (
            f"Target mismatch at idx {mr['target_idx']}: {mr['target_smiles']} vs {gr['target_smiles']}"
        )
        m_succ = int(mr["success"])
        g_succ = int(gr["success"])
        m_iter = int(mr["iterations"])
        g_iter = int(gr["iterations"])
        m_time = float(mr["planning_time_sec"])
        g_time = float(gr["planning_time_sec"])

        if m_succ == 1 and g_succ == 1:
            status = "Both Solved"
            both_solved += 1
            both_solved_iter_m.append(m_iter)
            both_solved_iter_g.append(g_iter)
            if mr["route_cost"] != "" and gr["route_cost"] != "":
                both_solved_cost_m.append(float(mr["route_cost"]))
                both_solved_cost_g.append(float(gr["route_cost"]))
            if mr["route_length"] != "" and gr["route_length"] != "":
                both_solved_len_m.append(int(mr["route_length"]))
                both_solved_len_g.append(int(gr["route_length"]))
        elif g_succ == 1 and m_succ == 0:
            status = "GINE Only"
            gine_only_solved += 1
        elif m_succ == 1 and g_succ == 0:
            status = "Morgan Only"
            morgan_only_solved += 1
        else:
            status = "Neither Solved"
            neither_solved += 1

        paired_rows.append(
            {
                "target_idx": mr["target_idx"],
                "target_smiles": mr["target_smiles"],
                "outcome": status,
                "morgan_success": m_succ,
                "gine_success": g_succ,
                "morgan_iterations": m_iter,
                "gine_iterations": g_iter,
                "iter_diff_gine_minus_morgan": g_iter - m_iter,
                "morgan_time_sec": m_time,
                "gine_time_sec": g_time,
                "morgan_cost": mr["route_cost"],
                "gine_cost": gr["route_cost"],
                "morgan_length": mr["route_length"],
                "gine_length": gr["route_length"],
            }
        )

    per_target_out = os.path.join(args.output_dir, "per_target_comparison.csv")
    with open(per_target_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        writer.writeheader()
        writer.writerows(paired_rows)

    # 2. Aggregate summary CSV
    metrics_to_compare = [
        ("num_targets", "Total Test Targets"),
        ("num_solved", "Solved Targets"),
        ("success_rate_pct", "Success Rate (%)"),
        ("failure_rate_pct", "Failure Rate (%)"),
        ("avg_iterations_all", "Avg Search Iterations (All Targets)"),
        ("avg_iterations_solved", "Avg Search Iterations (Solved Only)"),
        ("avg_planning_time_sec_all", "Avg Planning Time Sec (All Targets)"),
        ("avg_planning_time_sec_solved", "Avg Planning Time Sec (Solved Only)"),
        ("avg_route_cost_solved", "Avg Route Cost (Solved Only)"),
        ("avg_route_length_solved", "Avg Route Length (Solved Only)"),
    ]

    summary_csv_path = os.path.join(args.output_dir, "comparison_summary.csv")
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Morgan_Baseline_ExpA", "GINE_ValueNet_ExpB", "Delta_GINE_minus_Morgan"])
        for key, label in metrics_to_compare:
            mv = morgan_sum.get(key)
            gv = gine_sum.get(key)
            if isinstance(mv, (int, float)) and isinstance(gv, (int, float)):
                delta = round(gv - mv, 4)
            else:
                delta = "N/A"
            writer.writerow([label, mv, gv, delta])

        writer.writerow(["Both Solved Count", both_solved, both_solved, 0])
        writer.writerow(["GINE-Only Solved Count", 0, gine_only_solved, gine_only_solved])
        writer.writerow(["Morgan-Only Solved Count", morgan_only_solved, 0, -morgan_only_solved])
        writer.writerow(["Neither Solved Count", neither_solved, neither_solved, 0])
        if both_solved_iter_m:
            writer.writerow(
                [
                    "Paired Avg Iterations (Mutually Solved)",
                    round(float(np.mean(both_solved_iter_m)), 4),
                    round(float(np.mean(both_solved_iter_g)), 4),
                    round(float(np.mean(both_solved_iter_g) - np.mean(both_solved_iter_m)), 4),
                ]
            )
        if both_solved_cost_m:
            writer.writerow(
                [
                    "Paired Avg Route Cost (Mutually Solved)",
                    round(float(np.mean(both_solved_cost_m)), 4),
                    round(float(np.mean(both_solved_cost_g)), 4),
                    round(float(np.mean(both_solved_cost_g) - np.mean(both_solved_cost_m)), 4),
                ]
            )

    # 3. Generate 4-panel comparison chart
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    colors = ["#4C72B0", "#DD8452"]
    labels = ["Morgan Baseline\n(Exp A)", "GINE ValueNet\n(Exp B)"]

    # Panel 1: Success Rate (%)
    ax = axes[0, 0]
    sr_vals = [morgan_sum["success_rate_pct"], gine_sum["success_rate_pct"]]
    bars = ax.bar(labels, sr_vals, color=colors, width=0.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("1. Retrosynthesis Success Rate (190 Targets)")
    for b, v in zip(bars, sr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.2f}%", ha="center", fontweight="bold")

    # Panel 2: Average Search Iterations (All Targets)
    ax = axes[0, 1]
    it_vals = [morgan_sum["avg_iterations_all"], gine_sum["avg_iterations_all"]]
    bars = ax.bar(labels, it_vals, color=colors, width=0.5)
    ax.set_ylabel("Iterations (1-Step Calls)")
    ax.set_title("2. Average Search Iterations (Lower is Better)")
    for b, v in zip(bars, it_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}", ha="center", fontweight="bold")

    # Panel 3: Average Planning Time (sec)
    ax = axes[1, 0]
    tm_vals = [morgan_sum["avg_planning_time_sec_all"], gine_sum["avg_planning_time_sec_all"]]
    bars = ax.bar(labels, tm_vals, color=colors, width=0.5)
    ax.set_ylabel("Seconds / Target")
    ax.set_title("3. Average Planning Time (Lower is Better)")
    for b, v in zip(bars, tm_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}s", ha="center", fontweight="bold")

    # Panel 4: Head-to-Head Outcome Breakdown
    ax = axes[1, 1]
    cat_labels = ["Both Solved", "GINE Only", "Morgan Only", "Neither"]
    cat_counts = [both_solved, gine_only_solved, morgan_only_solved, neither_solved]
    cat_colors = ["#55A868", "#DD8452", "#4C72B0", "#8C8C8C"]
    bars = ax.bar(cat_labels, cat_counts, color=cat_colors, width=0.55)
    ax.set_ylabel("Number of Targets")
    ax.set_title("4. Head-to-Head Target Resolution Breakdown")
    for b, v in zip(bars, cat_counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha="center", fontweight="bold")

    plt.tight_layout()
    plot_path = os.path.join(args.output_dir, "comparison_plots.png")
    plt.savefig(plot_path, dpi=200)
    plt.close(fig)

    # 4. Optional training curves plot
    if args.history_csv and os.path.exists(args.history_csv):
        epochs, tr_tot, tr_pos, tr_neg, va_tot, va_pos, va_neg = [], [], [], [], [], [], []
        with open(args.history_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                epochs.append(int(row["epoch"]))
                tr_tot.append(float(row["train_total_loss"]))
                tr_pos.append(float(row["train_pos_mse"]))
                tr_neg.append(float(row["train_neg_hinge"]))
                va_tot.append(float(row["val_total_loss"]))
                va_pos.append(float(row["val_pos_mse"]))
                va_neg.append(float(row["val_neg_hinge"]))

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        axes[0].plot(epochs, tr_tot, label="Train Total")
        axes[0].plot(epochs, va_tot, label="Val Total")
        axes[0].set_title("Total Loss (MSE + Hinge)")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()

        axes[1].plot(epochs, tr_pos, label="Train Pos MSE")
        axes[1].plot(epochs, va_pos, label="Val Pos MSE")
        axes[1].set_title("Positive Target MSE")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()

        axes[2].plot(epochs, tr_neg, label="Train Neg Hinge")
        axes[2].plot(epochs, va_neg, label="Val Neg Hinge")
        axes[2].set_title("Negative Reaction Hinge Loss")
        axes[2].set_xlabel("Epoch")
        axes[2].legend()

        plt.tight_layout()
        curves_path = os.path.join(args.output_dir, "training_curves.png")
        plt.savefig(curves_path, dpi=200)
        plt.close(fig)
        print(f"Saved training curves plot to: {curves_path}")

    print("\n" + "=" * 65)
    print("COMPARISON SUMMARY: MORGAN BASELINE (EXP A) vs. GINE (EXP B)")
    print("=" * 65)
    with open(summary_csv_path, "r", encoding="utf-8") as f:
        print(f.read())
    print(f"Saved comparison outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()