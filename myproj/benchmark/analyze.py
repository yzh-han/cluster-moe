"""
Legacy Analysis Functions

This module provides backward-compatible analysis functions for existing code.
These functions have been superseded by the ExperimentAnalyzer class but are
maintained for compatibility.

Note: For new code, use ExperimentAnalyzer from analyze_simple module instead.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Optional, Union
import numpy as np
from matplotlib.lines import Line2D

from myproj.common import my_config
from .analyze_simple import ExperimentAnalyzer


def merge_train(train_dir: Path) -> None:
    """
    Legacy function to merge training data.
    
    Args:
        train_dir: Directory containing training CSV files
        
    Note: Use ExperimentAnalyzer._merge_train_data() for new code.
    """
    analyzer = ExperimentAnalyzer(Path("."))
    return analyzer._merge_train_data(train_dir)


def plot_metrics(
    metrics_dir: Path,
    metrics: List[str] = ["accuracy", "f1"],
) -> None:
    """
    Legacy function to plot metrics trends.
    
    Args:
        metrics_dir: Directory containing metrics CSV files
        metrics: List of metrics to plot
        
    Note: Use ExperimentAnalyzer.plot_policy_comparison() for new code.
    """
    metrics_dir = Path(metrics_dir)
    metrics_csvs = sorted(metrics_dir.glob("*.csv"))

    retrain_dir = metrics_dir.parent / "train"
    retrain_csvs = {
        int(p.stem.split("_")[0]): p 
        for p in retrain_dir.glob("*.csv") 
        if p.stem.isdigit()
    }  # Match by client ID

    if not metrics_csvs:
        print("No CSV files found in", metrics_dir)
        return

    for metric in metrics:
        # Create a new plot for each metric
        plt.figure(figsize=(12, 6))
        
        # Traverse each CSV file, each csv represents a client or server
        csv_file: Path
        for csv_file in metrics_csvs:
            metrics_df = pd.read_csv(csv_file)
            
            # Get current client ID, -1 is server, and set label
            cid = metrics_df["cid"].iloc[0]
            label = "Server" if cid == -1 else f"Client {cid}"
            
            # Draw main line and capture its color
            line, = plt.plot(
                metrics_df["cycle"], 
                metrics_df[metric], 
                label=label, 
                alpha=0.35 if cid != -1 else 1.0
            )
            line_color = line.get_color()

            # Add retrain markers (only for clients)
            if not (retrain_dir and cid != -1 and cid in retrain_csvs): 
                continue

            retrain_df = pd.read_csv(retrain_csvs[cid])
            retrain_df = retrain_df[retrain_df["epochs"] > 0]
            cycles = retrain_df["cycle"].unique()
            y_vals = metrics_df[metrics_df["cycle"].isin(cycles)][metric].values

            plt.scatter(
                cycles, y_vals, color=line_color, marker="x", s=50, alpha=0.35,
                label=f"Retrain@{cid}"
            )

        print(f"Plotting {metric} for {len(metrics_csvs)} files...")
        plt.xlabel("Cycle")
        plt.ylabel(metric.capitalize())
        plt.title(f"{metric.capitalize()} over Cycles ({csv_file.parent.parent.name})")
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)
        plt.grid(True)
        plt.margins(x=0)
        plt.tight_layout(rect=[0, 0, 1, 1])
        plt.savefig(metrics_dir / f"{metric}_trend.png")
        plt.close()
        print(f"Saved: {metrics_dir / f'{metric}_trend.png'}")

def plot_server_metrics(
    root: Path,
    metrics: List[str] = ["accuracy", "f1"],
) -> None:
    """
    Legacy function to plot server metrics comparison across policies.
    
    Args:
        root: Root directory containing policy subdirectories
        metrics: List of metrics to plot
        
    Note: Use ExperimentAnalyzer.plot_policy_comparison() for new code.
    """
    metric_dirs: List[Path] = [
        metric_dir for metric_dir in root.glob("*") 
        if metric_dir.is_dir() and not metric_dir.name.startswith("pre")
    ]

    policy_results = {
        metric_dir.name: pd.read_csv(metric_dir / "metrics" / "server.csv")  
        for metric_dir in metric_dirs
    }

    # Calculate cost range for scaling
    cost_all_df = pd.DataFrame()
    for label, metrics_df in policy_results.items():
        cost_df = pd.read_csv(Path(root) / label / "train" / "server.csv")
        cost_all_df = pd.concat([cost_all_df, cost_df], ignore_index=True)
    
    low = cost_all_df["computational_cost"].quantile(0.1)
    high = cost_all_df["computational_cost"].quantile(0.9)
    global_log_min = np.log1p(cost_all_df["computational_cost"].clip(lower=low, upper=high)).min()
    global_log_max = np.log1p(cost_all_df["computational_cost"].clip(lower=low, upper=high)).max()

    plt.figure(figsize=(12, 6))
    for metric in metrics:
        handles = []
        for label, metrics_df in policy_results.items():
            cost_df = pd.read_csv(Path(root) / label / "train" / "server.csv")
            
            # Draw main line and capture its color
            line, = plt.plot(
                metrics_df["cycle"], 
                metrics_df[metric], 
                label=label, 
                alpha=1 if label.startswith("cluster") or label.startswith("never") else 0.35
            )
            line_color = line.get_color()
            line_alpha = line.get_alpha()
        
            # Add retrain markers with cost-based sizing
            if cost_df.empty:
                continue
            cost_df = cost_df[cost_df["computational_cost"] > 0]
            
            # Global clip + log scaling
            costs_clipped = cost_df["computational_cost"].clip(lower=low, upper=high)
            costs_log = np.log1p(costs_clipped)
            
            # Global normalization
            sizes = 20 + (costs_log - global_log_min) / (global_log_max - global_log_min) * 180

            cycles = cost_df["cycle"].unique()
            y_vals = metrics_df[metrics_df["cycle"].isin(cycles)][metric].values

            plt.scatter(
                cycles, y_vals, color=line_color, marker="*", s=sizes, alpha=line_alpha,
            )
            
            handles.append(Line2D([0], [0], color=line_color, label=label))
            handles.append(Line2D([0], [0], color=line_color, label=f"Retrain@{label}", 
                                 marker="*", markersize=10))
            
        print(f"Plotting comparison...")
        plt.xlabel("Cycle")
        plt.ylabel(metric.capitalize())
        plt.title(f"{metric.capitalize()} over Cycles ({root.name})")
        plt.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)
        plt.grid(True)
        plt.margins(x=0)
        plt.tight_layout(rect=[0, 0, 1, 1])
        plt.savefig(root / f"{metric}_trend.png")
        plt.close()
        print(f"Saved: {root / f'{metric}_trend.png'}")


def analyze_retrain_summary(save_dir: Path) -> None:
    """
    Analyze and summarize retraining statistics.
    
    Args:
        save_dir: Directory containing training CSV files
        
    Note: This function generates a summary CSV with retrain statistics.
    """
    save_dir = Path(save_dir)
    csv_files = sorted(save_dir.glob("*.csv"))
    
    if not csv_files:
        print("No CSV files found in", save_dir)
        return
    
    summary_rows = []

    for file in csv_files:
        df = pd.read_csv(file)
        if df.empty:
            continue

        cid = df["cid"].iloc[0]
        unique_rounds = df["round"].nunique()
        retrain_times = len(df)
        total_epochs = df["epochs"].sum()

        summary_rows.append({
            "cid": cid,
            "unique_rounds": unique_rounds,
            "retrain_times": retrain_times,
            "total_epochs": total_epochs
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(save_dir / "summary.csv", index=False)
    print(f"Saved retrain summary to {save_dir / 'summary.csv'}")


def analyze_policy_efficiency(
    root: Path, 
    model_parameters: Optional[int] = None
) -> Optional[pd.DataFrame]:
    """
    Analyze efficiency metrics of different retraining policies.
    
    This function compares the efficiency of different retraining policies by
    calculating the accuracy gain relative to computational cost.
    
    Args:
        root: Root directory containing policy experiment results
        model_parameters: Number of model parameters (unused, kept for compatibility)
        
    Returns:
        DataFrame with efficiency analysis results, or None if no data found
        
    Note: Use ExperimentAnalyzer.calculate_efficiency() for new code.
    """
    root = Path(root)
    
    # Get all policy directories
    policy_dirs = [d for d in root.glob("*") if d.is_dir() and not d.name.startswith("pre")]
    
    if not policy_dirs:
        print("No policy directories found in", root)
        return None
    
    results = []
    never_avg_accuracy = None
    
    # First pass: Calculate basic metrics and find never policy average accuracy
    for policy_dir in policy_dirs:
        policy_name = policy_dir.name
        
        # Read metrics data (server.csv contains global metrics)
        metrics_file = policy_dir / "metrics" / "server.csv"
        if not metrics_file.exists():
            print(f"Warning: {metrics_file} not found, skipping {policy_name}")
            continue
        
        metrics_df = pd.read_csv(metrics_file)
        avg_accuracy = metrics_df["accuracy"].mean()
        
        # If this is never policy, save its average accuracy as baseline
        if policy_name.lower().startswith("never"):
            never_avg_accuracy = avg_accuracy
        
        # Read training data to calculate total computational cost
        train_dir = policy_dir / "train"
        total_epochs = 0
        total_computational_cost = 0
        
        if train_dir.exists():
            train_files = list(train_dir.glob("*.csv"))
            for train_file in train_files:
                try:
                    # Skip server.csv
                    if train_file.name.startswith("server"):
                        continue
                    train_df = pd.read_csv(train_file)
                    if not train_df.empty:
                        # Calculate computational cost per row: epochs * parameters
                        train_df['computational_cost'] = train_df['epochs'] * train_df['parameters']
                        
                        # Accumulate total computational cost and epochs
                        total_computational_cost += train_df['computational_cost'].sum()
                        total_epochs += train_df["epochs"].sum()
                except Exception as e:
                    print(f"Warning: Error reading {train_file}: {e}")
                    continue
        
        results.append({
            "policy": policy_name,
            "avg_accuracy": avg_accuracy,
            "total_epochs": total_epochs,
            "computational_cost": total_computational_cost,
        })
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    if never_avg_accuracy is None:
        print("Warning: No 'never' policy found, using minimum accuracy as baseline")
        never_avg_accuracy = results_df["avg_accuracy"].min()
    
    # Second pass: Calculate relative metrics
    results_df["accuracy_gain"] = results_df["avg_accuracy"] - never_avg_accuracy
    
    # Calculate efficiency, handling computational_cost = 0
    results_df["efficiency_raw"] = results_df.apply(
        lambda row: float('inf') if row["computational_cost"] == 0 
        else row["accuracy_gain"] / row["computational_cost"], 
        axis=1
    )
    
    # Normalize efficiency to 0-100 range
    finite_efficiency = results_df[results_df["efficiency_raw"] != float('inf')]["efficiency_raw"]
    
    if len(finite_efficiency) > 0:
        min_eff = finite_efficiency.min()
        max_eff = finite_efficiency.max()
        
        # Handle case where all values are equal
        if max_eff == min_eff:
            results_df["efficiency"] = results_df["efficiency_raw"].apply(
                lambda x: 100.0 if x == float('inf') else 50.0
            )
        else:
            # Normalize to 0-100 range
            results_df["efficiency"] = results_df["efficiency_raw"].apply(
                lambda x: 0 if x == float('inf') 
                else (x - min_eff) / (max_eff - min_eff) * 100
            )
    else:
        # If all values are infinite
        results_df["efficiency"] = 100.0
    
    # Sort by efficiency
    results_df = results_df.sort_values("efficiency", ascending=False)
    
    # Format numerical display
    results_df["avg_accuracy"] = results_df["avg_accuracy"].round(4)
    results_df["accuracy_gain"] = results_df["accuracy_gain"].round(4)
    results_df["computational_cost"] = results_df["computational_cost"].astype(int)
    results_df["efficiency"] = results_df["efficiency"].round(2)
    
    # Save results
    output_file = root / "efficiency_analysis.csv"
    results_df.to_csv(output_file, index=False)
    
    print(f"\nSaved detailed results to: {output_file}")
    
    return results_df

