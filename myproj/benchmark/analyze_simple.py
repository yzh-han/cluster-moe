"""
Experiment Analysis Tools
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np


class ExperimentAnalyzer:
    """
    Comprehensive experiment analysis framework for federated learning.
    
    This class provides tools for analyzing experimental results across multiple
    datasets, trails, and retraining policies. It generates publication-quality
    charts and efficiency metrics.
    
    Attributes:
        results_root: Root directory containing experimental results
        policy_name_map: Mapping from internal policy names to display names
    """
    
    def __init__(self, results_root: Path):
        """
        Initialize the analyzer.
        
        Args:
            results_root: Root directory containing experimental results
        """
        self.results_root = Path(results_root)
        # Policy name mapping for display
        self.policy_name_map = {
            'cluster': 'Cluster-MoE',
            'selective_avg': 'GA-Drop',
            'global_avg': 'GA-All',
            'client': 'AC-Drop',
            'periodic': 'Periodic',
            'client_drop': 'AC-All',
            'never': 'Never',
        }

        self.figsize = (8, 4)

    def map_policy_name(self, name: str) -> str:
        """Map internal policy name to display name."""
        return self.policy_name_map.get(name, name)
    def load_experiment_data(
        self, 
        dataset_names: List[str], 
        trails: List[int]
    ) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Load experimental data from multiple datasets and trails.
        
        Args:
            dataset_names: List of dataset directory names
            trails: List of trail numbers to load
            
        Returns:
            Nested dictionary: {dataset: {policy: dataframe}}
        """
        experiment_data = {}
        
        for dataset in dataset_names:
            experiment_data[dataset] = {}
            dataset_path = self.results_root / dataset
            
            if not dataset_path.exists():
                print(f"Warning: Dataset path {dataset_path} not found")
                continue
                
            # Collect policy data across all trails
            policy_data = {}
            
            for trail in trails:
                trail_path = dataset_path / str(trail)
                if not trail_path.exists():
                    continue
                    
                policy_dirs = [d for d in trail_path.glob("*") if d.is_dir()]
                
                for policy_dir in policy_dirs:
                    policy_name = policy_dir.name
                    
                    # Load metrics data
                    metrics_file = policy_dir / "metrics" / "server.csv"
                    if metrics_file.exists():
                        metrics_df = pd.read_csv(metrics_file)
                        metrics_df['trail'] = trail
                        metrics_df['dataset'] = dataset
                        
                        if policy_name not in policy_data:
                            policy_data[policy_name] = []
                        policy_data[policy_name].append(metrics_df)
                        
                    # Merge training data
                    train_dir = policy_dir / "train"
                    if train_dir.exists():
                        self._merge_train_data(train_dir)
            
            # Combine all trail data for each policy
            for policy_name, dfs in policy_data.items():
                if dfs:
                    experiment_data[dataset][policy_name] = pd.concat(dfs, ignore_index=True)
                    
        return experiment_data
    
    def _merge_train_data(self, train_dir: Path) -> None:
        """
        Merge training data from individual client files into server summary.
        
        Args:
            train_dir: Directory containing training CSV files
        """
        if (train_dir / "server.csv").exists():
            return  # Already exists, skip
            
        csvs = [csv for csv in train_dir.glob("*.csv") if csv.name != "server.csv"]
        
        if not csvs:
            return
            
        merged_df = pd.concat([pd.read_csv(csv) for csv in csvs], ignore_index=True)
        merged_df['computational_cost'] = merged_df['epochs'] * merged_df['parameters']
        cost_df = merged_df.groupby('cycle', as_index=False)['computational_cost'].sum()
        cost_df.to_csv(train_dir / "server.csv", index=False)
    
    def _plot_accuracy_chart(
        self, 
        policy_data: Dict[str, pd.DataFrame], 
        output_file: Path, 
        title: str, 
        trail_filter: Optional[int] = None
    ) -> None:
        """
        Generate accuracy trend chart for policies.
        
        Args:
            policy_data: Dictionary mapping policy names to dataframes
            output_file: Output file path for the chart
            title: Chart title
            trail_filter: If specified, plot only this trail; otherwise plot averages
        """
        plt.figure(figsize=self.figsize)
        
        # Sort policies: cluster first, never last
        def policy_sort_key(item):
            policy_name = item[0]
            mapped = self.map_policy_name(policy_name)
            if mapped == 'Cluster-MoE':
                return '0_Cluster-MoE'
            elif mapped == 'Never':
                return 'z_Never'
            else:
                return mapped
        
        sorted_policies = sorted(policy_data.items(), key=policy_sort_key)
        
        for policy_name, metrics_df in sorted_policies:
            display_name = self.map_policy_name(policy_name)
            if 'accuracy' not in metrics_df.columns:
                continue
            
            # Filter data based on trail_filter
            if trail_filter is not None:
                plot_df = metrics_df[metrics_df['trail'] == trail_filter]
                if plot_df.empty:
                    continue
            else:
                # Calculate average across all trails
                plot_df = metrics_df.groupby('cycle')['accuracy'].mean().reset_index()
            
            # Plot line with appropriate styling
            alpha = 1.0 if policy_name in ['cluster', 'never'] else 0.30
            
            # Set specific colors for key policies
            if policy_name == 'cluster':
                color = 'red'
            elif policy_name == 'never':
                color = 'gray'
            else:
                color = None  # Use default color
            
            line, = plt.plot(plot_df['cycle'], plot_df['accuracy'], 
                           label=display_name, alpha=alpha, linewidth=2, color=color)
            line_color = line.get_color()
            
            # Add retrain markers
            if trail_filter is not None:
                retrain_cycles = self._get_single_trail_retrain_cycles(policy_name, trail_filter, metrics_df)
            else:
                retrain_cycles = self._get_retrain_cycles(policy_name, metrics_df)
            
            if retrain_cycles:
                retrain_acc = plot_df[plot_df['cycle'].isin(retrain_cycles)]['accuracy'].values
                if len(retrain_acc) == len(retrain_cycles):
                    # plt.scatter(retrain_cycles, retrain_costs, color=line_color, 
                    #           marker="x", s=50, alpha=(alpha_line), label=f"  @retrain")
                    plt.scatter(retrain_cycles, retrain_acc, color=line_color, 
                                marker="x", s=50, alpha=(alpha-0.1),
                                label=f"  @retrain" if self.figsize[0] > 6 else None
                    )

        plt.xlabel("Cycle")
        plt.ylabel("Accuracy")
        if self.figsize[0] > 6:
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)
        else:
            plt.legend(
                loc='lower center',
                bbox_to_anchor=(0.5, 1.02),
                ncol=4,
                frameon=False,
                fontsize=9,
                columnspacing=0.8,
                handlelength=1.5,
                handletextpad=0.3,
                borderaxespad=0.1
            )
        plt.grid(True, alpha=0.3)
        plt.margins(x=0)
        plt.tight_layout(rect=[0, 0, 1, 1])
        
        plt.savefig(output_file, dpi=600, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_file}")

    def plot_policy_comparison(self, policy_data: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        """
        Generate policy comparison chart with averaged data across all trails.
        
        Args:
            policy_data: Dictionary mapping policy names to dataframes
            output_dir: Output directory for charts
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / "accuracy_comparison.png"
        self._plot_accuracy_chart(policy_data, output_file, "Policy Comparison")

    def plot_individual_trails(self, policy_data: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        """
        Generate individual charts for each trail.
        
        Args:
            policy_data: Dictionary mapping policy names to dataframes
            output_dir: Output directory for charts
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all trails
        all_trails = set()
        for metrics_df in policy_data.values():
            if 'trail' in metrics_df.columns:
                all_trails.update(metrics_df['trail'].unique())
        
        all_trails = sorted(list(all_trails))
        
        for trail in all_trails:
            output_file = output_dir / f"accuracy_trail_{trail}.png"
            self._plot_accuracy_chart(policy_data, output_file, 
                                    f"Policy Comparison - Trail {trail}", trail_filter=trail)
    
    def _plot_cost_chart(
        self, 
        policy_data: Dict[str, pd.DataFrame], 
        output_file: Path, 
        title: str, 
        trail_filter: Optional[int] = None
    ) -> None:
        """
        Generate computational cost accumulation chart for policies.
        
        Args:
            policy_data: Dictionary mapping policy names to dataframes
            output_file: Output file path for the chart
            title: Chart title
            trail_filter: If specified, plot only this trail; otherwise plot totals
        """
        plt.figure(figsize=self.figsize)

        # Sort policies: cluster first, never last
        def policy_sort_key(item):
            policy_name = item[0]
            mapped = self.map_policy_name(policy_name)
            if mapped == 'Cluster-MoE':
                return '0_Cluster-MoE'
            elif mapped == 'Never':
                return 'z_Never'
            else:
                return mapped
        
        sorted_policies = sorted(policy_data.items(), key=policy_sort_key)
        
        # Get the range of all cycles
        all_cycles = set()
        for policy_name, metrics_df in sorted_policies:
            if 'cycle' in metrics_df.columns:
                all_cycles.update(metrics_df['cycle'].unique())
        
        if all_cycles:
            max_cycle = max(all_cycles)
        else:
            max_cycle = 1500  # Default maximum cycle
        
        for policy_name, metrics_df in sorted_policies:
            display_name = self.map_policy_name(policy_name)
            if metrics_df.empty:
                continue
            
            if trail_filter is not None:
                # Single trail cost data
                trail_df = metrics_df[metrics_df['trail'] == trail_filter]
                if trail_df.empty:
                    continue
                
                dataset = trail_df['dataset'].iloc[0]
                cost_file = self.results_root / dataset / str(trail_filter) / policy_name / "train" / "server.csv"
                
                if cost_file.exists():
                    cost_df = pd.read_csv(cost_file)
                else:
                    continue
            else:
                # Average cost data across all trails
                all_cost_data = []
                
                for _, row in metrics_df[['dataset', 'trail']].drop_duplicates().iterrows():
                    cost_file = self.results_root / row['dataset'] / str(row['trail']) / policy_name / "train" / "server.csv"
                    if cost_file.exists():
                        cost_df = pd.read_csv(cost_file)
                        cost_df['trail'] = row['trail']
                        all_cost_data.append(cost_df)
                
                if not all_cost_data:
                    continue
                
                # Combine all trail cost data and calculate total cost
                combined_cost_df = pd.concat(all_cost_data, ignore_index=True)
                cost_df = combined_cost_df.groupby('cycle')['computational_cost'].sum().reset_index()
            
            # Ensure starting from cycle 0
            if not cost_df.empty and cost_df['cycle'].min() > 0:
                zero_row = pd.DataFrame({'cycle': [0], 'computational_cost': [0.0]})
                cost_df = pd.concat([zero_row, cost_df], ignore_index=True)
                cost_df = cost_df.sort_values('cycle').reset_index(drop=True)
            
            # Ensure ending at maximum cycle
            if not cost_df.empty and cost_df['cycle'].max() < max_cycle:
                last_cost = float(cost_df['computational_cost'].sum())
                final_row = pd.DataFrame({'cycle': [max_cycle], 'computational_cost': [0.0]})
                cost_df = pd.concat([cost_df, final_row], ignore_index=True)
                cost_df = cost_df.sort_values('cycle').reset_index(drop=True)
            
            # Ensure correct data types
            cost_df['cycle'] = cost_df['cycle'].astype(int)
            cost_df['computational_cost'] = cost_df['computational_cost'].astype(float)
            
            # Calculate cumulative cost
            cost_df['cumulative_cost'] = cost_df['computational_cost'].astype(float).cumsum()
            plot_df = cost_df
            
            # Plot lines with appropriate styling
            alpha_line = 1.0 if policy_name in ['cluster', 'never'] else 0.5
            alpha_fill = 0.3 if policy_name in ['cluster', 'never'] else 0.15
            
            # Set specific colors for key policies
            if policy_name == 'cluster':
                color = 'red'
            elif policy_name == 'never':
                color = 'gray'
            else:
                color = None
            
            # Draw line
            line, = plt.plot(plot_df['cycle'], plot_df['cumulative_cost'], 
                           label=display_name, alpha=alpha_line, linewidth=2, color=color)
            line_color = line.get_color()
            
            # Fill area (using line color)
            plt.fill_between(plot_df['cycle'], 0, plot_df['cumulative_cost'], 
                           color=line_color, alpha=alpha_fill)
            
            # Add retrain markers
            if trail_filter is not None:
                retrain_cycles = self._get_single_trail_retrain_cycles(policy_name, trail_filter, metrics_df)
            else:
                retrain_cycles = self._get_retrain_cycles(policy_name, metrics_df)
            
            if retrain_cycles:
                retrain_costs = plot_df[plot_df['cycle'].isin(retrain_cycles)]['cumulative_cost'].values
                if len(retrain_costs) == len(retrain_cycles):
                    plt.scatter(retrain_cycles, retrain_costs, color=line_color, 
                              marker="x", s=50, alpha=(alpha_line),
                              label=f"  @retrain" if self.figsize[0] > 6 else None
                    )
        
        plt.xlabel("Cycle")
        plt.ylabel("Cumulative Computational Cost")
        # plt.title(title)
        if self.figsize[0] > 6:
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)
        else:
            plt.legend(
                loc='lower center',
                bbox_to_anchor=(0.5, 1.02),
                ncol=4,
                frameon=False,
                fontsize=9,
                columnspacing=0.8,
                handlelength=1.5,
                handletextpad=0.3,
                borderaxespad=0.1
            )
        plt.grid(True, alpha=0.3)
        plt.margins(x=0)
        plt.tight_layout(rect=[0, 0, 1, 1])
        
        plt.savefig(output_file, dpi=600, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_file}")

    def plot_computational_cost(self, policy_data: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        """
        Generate computational cost accumulation chart with averaged data across all trails.
        
        Args:
            policy_data: Dictionary mapping policy names to dataframes
            output_dir: Output directory for charts
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / "computational_cost.png"
        self._plot_cost_chart(policy_data, output_file, "Computational Cost Accumulation")
    
    def plot_individual_trail_costs(self, policy_data: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        """
        Generate individual computational cost accumulation charts for each trail.
        
        Args:
            policy_data: Dictionary mapping policy names to dataframes
            output_dir: Output directory for charts
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all trails
        all_trails = set()
        for metrics_df in policy_data.values():
            if 'trail' in metrics_df.columns:
                all_trails.update(metrics_df['trail'].unique())
        
        all_trails = sorted(list(all_trails))
        
        for trail in all_trails:
            output_file = output_dir / f"computational_cost_trail_{trail}.png"
            self._plot_cost_chart(policy_data, output_file, 
                                f"Computational Cost Accumulation - Trail {trail}", trail_filter=trail)
    
    def _get_single_trail_retrain_cycles(self, policy_name: str, trail: int, metrics_df: pd.DataFrame) -> List[int]:
        """
        Get list of retrain cycles for a single trail.
        
        Args:
            policy_name: Name of the policy
            trail: Trail number
            metrics_df: Metrics dataframe
            
        Returns:
            List of cycle numbers where retraining occurred
        """
        dataset = metrics_df[metrics_df['trail'] == trail]['dataset'].iloc[0] if not metrics_df.empty else ""
        
        cost_file = self.results_root / dataset / str(trail) / policy_name / "train" / "server.csv"
        if cost_file.exists():
            cost_df = pd.read_csv(cost_file)
            return cost_df[cost_df['computational_cost'] > 0]['cycle'].tolist()
        
        return []
    
    def _get_retrain_cycles(self, policy_name: str, metrics_df: pd.DataFrame) -> List[int]:
        """
        Get list of retrain cycles across all trails.
        
        Args:
            policy_name: Name of the policy
            metrics_df: Metrics dataframe
            
        Returns:
            Sorted list of unique cycle numbers where retraining occurred
        """
        retrain_cycles = []
        
        # Get retrain cycles from all trails
        for _, row in metrics_df[['dataset', 'trail']].drop_duplicates().iterrows():
            cost_file = self.results_root / row['dataset'] / str(row['trail']) / policy_name / "train" / "server.csv"
            if cost_file.exists():
                cost_df = pd.read_csv(cost_file)
                cycles_with_cost = cost_df[cost_df['computational_cost'] > 0]['cycle'].tolist()
                retrain_cycles.extend(cycles_with_cost)
        
        # Return deduplicated and sorted cycle list
        return sorted(list(set(retrain_cycles)))
    
    def _get_never_accuracy(self, df: pd.DataFrame) -> float:
        """
        Get accuracy of 'never' policy from DataFrame.
        
        Args:
            df: DataFrame containing policy results
            
        Returns:
            Average accuracy of never policy
            
        Raises:
            ValueError: If no 'never' policy found
        """
        never_row = df[df['policy'] == 'never']
        if not never_row.empty:
            return never_row['avg_accuracy'].iloc[0]
        raise ValueError("No 'never' policy found in DataFrame")
    
    def _calculate_accuracy_gain(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate accuracy gain relative to 'never' policy.
        
        Args:
            df: DataFrame containing policy results
            
        Returns:
            DataFrame with accuracy_gain column added
        """
        df = df.copy()
        never_accuracy = self._get_never_accuracy(df)
        df["accuracy_gain"] = df["avg_accuracy"] - never_accuracy
        return df
    
    def _calculate_efficiency(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate raw efficiency metrics.
        
        Args:
            df: DataFrame containing policy results
            
        Returns:
            DataFrame with efficiency column added
        """
        df = df.copy()
        
        # Ensure correct data types
        df["avg_accuracy"] = pd.to_numeric(df["avg_accuracy"], errors='coerce')
        df["computational_cost"] = pd.to_numeric(df["computational_cost"], errors='coerce')
        df["accuracy_gain"] = pd.to_numeric(df["accuracy_gain"], errors='coerce')
        
        # Calculate efficiency, avoiding division by zero
        df["efficiency"] = df["accuracy_gain"] / (df["computational_cost"] + 1.0) * 1e12  # +1 to avoid division by zero
        
        return df
    
    def _normalize_efficiency(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize efficiency to 0-100 range.
        
        Args:
            df: DataFrame containing efficiency values
            
        Returns:
            DataFrame with norm_eff column added
        """
        df = df.copy()
        
        # Ensure efficiency column is numeric
        df["efficiency"] = pd.to_numeric(df["efficiency"], errors='coerce')
        
        # Handle finite efficiency values
        finite_eff = df[df["efficiency"] != float('inf')]["efficiency"]
        finite_eff = finite_eff[np.isfinite(finite_eff)]  # Ensure finite values
        
        if len(finite_eff) > 0:
            min_eff = float(finite_eff.min())
            max_eff = float(finite_eff.max())
            
            # Avoid division by zero
            if max_eff == min_eff:
                df["norm_eff"] = 50.0  # If all values are the same, set to middle value
            else:
                # Normalize to 0-100 range
                df["norm_eff"] = df["efficiency"].apply(
                    lambda x: 100.0 if x == float('inf') or not np.isfinite(x)
                    else (float(x) - min_eff) / (max_eff - min_eff) * 100
                )
        else:
            # All values are infinite or NaN
            df["norm_eff"] = 100.0
            
        return df
    
    def _calculate_policy_metrics(
        self, 
        policy_data: Dict[str, pd.DataFrame], 
        trail_filter: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Calculate policy metrics for efficiency analysis.
        
        Args:
            policy_data: Dictionary mapping policy names to dataframes
            trail_filter: If specified, calculate for only this trail
            
        Returns:
            DataFrame with policy metrics including efficiency scores
        """
        results = []
        
        for policy_name, metrics_df in policy_data.items():
            if metrics_df.empty or 'accuracy' not in metrics_df.columns:
                continue
            
            # Filter data based on trail_filter
            if trail_filter is not None:
                filtered_df = metrics_df[metrics_df['trail'] == trail_filter]
                if filtered_df.empty:
                    continue
                # Single trail average accuracy
                avg_accuracy = filtered_df['accuracy'].mean()
                
                # Single trail cost
                total_cost = 0
                dataset = filtered_df['dataset'].iloc[0] if not filtered_df.empty else ""
                cost_file = self.results_root / dataset / str(trail_filter) / policy_name / "train" / "server.csv"
                if cost_file.exists():
                    cost_df = pd.read_csv(cost_file)
                    total_cost = cost_df['computational_cost'].sum()
            else:
                # Average accuracy across all trails
                trail_averages = metrics_df.groupby('trail')['accuracy'].mean()
                avg_accuracy = trail_averages.mean()
                
                # Total cost across all trails
                total_cost = 0
                for _, row in metrics_df[['dataset', 'trail']].drop_duplicates().iterrows():
                    cost_file = self.results_root / row['dataset'] / str(row['trail']) / policy_name / "train" / "server.csv"
                    if cost_file.exists():
                        cost_df = pd.read_csv(cost_file)
                        total_cost += cost_df['computational_cost'].sum()
            
            results.append({
                "policy": policy_name,
                "avg_accuracy": avg_accuracy,
                "computational_cost": total_cost,
            })
        
        df = pd.DataFrame(results)
        
        # Calculate relative metrics
        if not df.empty:
            df = self._calculate_accuracy_gain(df)
            df = self._calculate_efficiency(df)
            df = self._normalize_efficiency(df)
            df = df.sort_values("norm_eff", ascending=False)
        else:
            df["accuracy_gain"] = 0
            df["efficiency"] = 0

        return df

    def calculate_efficiency(self, policy_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Calculate efficiency metrics averaged across all trails.
        
        Args:
            policy_data: Dictionary mapping policy names to dataframes
            
        Returns:
            DataFrame with efficiency analysis results
        """
        return self._calculate_policy_metrics(policy_data)

    def calculate_trail_efficiency(self, policy_data: Dict[str, pd.DataFrame]) -> Dict[int, pd.DataFrame]:
        """
        Calculate efficiency metrics for each individual trail.
        
        Args:
            policy_data: Dictionary mapping policy names to dataframes
            
        Returns:
            Dictionary mapping trail numbers to efficiency DataFrames
        """
        trail_results = {}
        
        # Get all trails
        all_trails = set()
        for metrics_df in policy_data.values():
            if 'trail' in metrics_df.columns:
                all_trails.update(metrics_df['trail'].unique())
        
        all_trails = sorted(list(all_trails))
        
        for trail in all_trails:
            trail_results[trail] = self._calculate_policy_metrics(policy_data, trail_filter=trail)
        
        return trail_results

    def analyze_all(self, dataset_names: List[str], trails: List[int], output_dir: Path) -> pd.DataFrame:
        """
        Comprehensive analysis of all experimental data.
        
        This method performs a complete analysis including:
        - Data loading from multiple datasets and trails
        - Chart generation (accuracy trends, cost accumulation)
        - Efficiency calculation and comparison
        - Summary report generation
        
        Args:
            dataset_names: List of dataset directory names to analyze
            trails: List of trail numbers to include
            output_dir: Output directory for results and charts
            
        Returns:
            DataFrame with overall summary results
        """
        print("Loading data...")
        experiment_data = self.load_experiment_data(dataset_names, trails)
        
        all_results = []
        
        for dataset_name, policy_data in experiment_data.items():
            print(f"\nAnalyzing {dataset_name}...")
            
            # Generate charts
            dataset_output = output_dir / dataset_name
            self.plot_policy_comparison(policy_data, dataset_output)
            
            # Generate individual trail charts
            self.plot_individual_trails(policy_data, dataset_output)
            
            # Generate computational cost accumulation charts
            self.plot_computational_cost(policy_data, dataset_output)
            
            # Generate individual trail computational cost charts
            self.plot_individual_trail_costs(policy_data, dataset_output)
            
            # Calculate efficiency metrics
            efficiency_df = self.calculate_efficiency(policy_data)
            # efficiency_df['dataset'] = dataset_name  # Not outputting dataset column
            all_results.append(efficiency_df)
            
            # Calculate efficiency for each trail
            trail_efficiency = self.calculate_trail_efficiency(policy_data)
            
            # Save individual dataset results
            out_eff_fd = efficiency_df.copy()
            out_eff_fd['policy'] = out_eff_fd['policy'].map(self.map_policy_name)
            out_eff_fd['computational_cost'] = out_eff_fd['computational_cost'] / 1e9
            out_eff_fd = out_eff_fd.round(2)
            out_eff_fd.to_csv(dataset_output / "efficiency.csv", index=False)
            print(out_eff_fd.to_string(index=False))

            # Save efficiency results for each trail
            for trail, trail_df in trail_efficiency.items():
                out_trail_df = trail_df.copy()
                out_trail_df['policy'] = out_trail_df['policy'].map(self.map_policy_name)
                out_trail_df['computational_cost'] = out_trail_df['computational_cost'] / 1e9
                out_trail_df = out_trail_df.round(2)
                out_trail_df.to_csv(dataset_output / f"efficiency_trail_{trail}.csv", index=False)
                print(f"\n--- Trail {trail} Efficiency ---")
                print(out_trail_df.to_string(index=False))
        
        # Combine all results
        if all_results:
            combined_df = pd.concat(all_results, ignore_index=True)
            summary_df = combined_df.groupby("policy").agg({
                "avg_accuracy": "mean",
                # "accuracy_gain": "mean",
                "computational_cost": "sum",
                # "efficiency": "mean"
            }).reset_index()
            summary_df = self._calculate_accuracy_gain(summary_df)
            summary_df = self._calculate_efficiency(summary_df)
            summary_df = self._normalize_efficiency(summary_df)
            summary_df = summary_df.sort_values("norm_eff", ascending=False)
            
            out_summary_df = summary_df.copy()
            out_summary_df['policy'] = out_summary_df['policy'].map(self.map_policy_name)
            out_summary_df['computational_cost'] = out_summary_df['computational_cost'] / 1e9
            out_summary_df = out_summary_df.round(2)

            out_summary_df.to_csv(output_dir / "overall_summary.csv", index=False)
            print(f"\n=== Overall Summary ===")
            print(out_summary_df.to_string(index=False))

            return out_summary_df
        
        return pd.DataFrame()

# Simple utility function
def analyze_experiments(
    results_root: str, 
    datasets: List[str] = ["dg5_parquet", "pacs_parquet", "drift_domain_net_parquet"],
    trails: List[int] = [1, 2, 3, 4, 5],
    output_dir: str = "analysis_output"
) -> pd.DataFrame:
    """
    One-click analysis of experiment results.
    
    Args:
        results_root: Root directory containing experimental results
        datasets: List of dataset names to analyze
        trails: List of trail numbers to include
        output_dir: Output directory for analysis results
        
    Returns:
        DataFrame with overall experiment summary
    """
    analyzer = ExperimentAnalyzer(Path(results_root))
    return analyzer.analyze_all(datasets, trails, Path(output_dir))
