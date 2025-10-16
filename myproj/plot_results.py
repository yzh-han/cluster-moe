#!/usr/bin/env python3
"""
Plot Results Script

This script provides a command-line interface for analyzing and plotting
experimental results using the analyze_simple module.

Examples:
    # Analyze all datasets with default settings
    # python -m myproj.plot_results --results_root <results_root> --output_dir <output_dir> \\
    #                                 --datasets <datasets> --trails <trails>
    
    python -m myproj.plot_results \
        --results_root results \
        --output_dir analysis_output \
        --datasets example_parquet \
        --trails 1

Output Structure:
    analysis_output/
    ├── overall_summary.csv              # Overall experiment summary
    ├── dg5_parquet/
    │   ├── efficiency.csv               # Efficiency metrics
    │   ├── efficiency_trail_1.csv       # Trail-specific efficiency
    │   ├── accuracy_comparison.png      # Accuracy comparison charts
    │   ├── accuracy_trail_1.png         # Individual trail accuracy
    │   ├── computational_cost.png       # Cost accumulation charts
    │   └── computational_cost_trail_1.png
    ├── pacs_parquet/
    │   └── ...
    └── drift_domain_net_parquet/
        └── ...
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from myproj.benchmark.analyze_simple import analyze_experiments, ExperimentAnalyzer


def plot_all_results(
    results_root: str,
    output_dir: str,
    datasets: Optional[List[str]] = None,
    trails: Optional[List[int]] = None,
    verbose: bool = True
):
    """
    Analyze and plot all experimental results.
    
    This function performs comprehensive analysis across multiple datasets and trails,
    generating comparison charts, efficiency metrics, and summary reports.
    
    Args:
        results_root: Root directory containing experimental results
        output_dir: Output directory for analysis results and plots
        datasets: List of dataset names to analyze (defaults to all available)
        trails: List of trail numbers to include (defaults to [1,])
        verbose: Whether to print detailed progress information
    
    Returns:
        pandas.DataFrame: Overall summary of all experiments
    
    Examples:
        # Basic usage with defaults
        summary = plot_all_results("results", "analysis_output")
        
        # Custom datasets and trails
        summary = plot_all_results(
            results_root="results",
            output_dir="custom_analysis", 
            datasets=["dg5_parquet", "pacs_parquet"],
            trails=[1, 2, 3],
            verbose=False
        )
    
    Generated Files:
        - overall_summary.csv: Combined results across all datasets
        - {dataset}/efficiency.csv: Efficiency metrics per dataset
        - {dataset}/accuracy_comparison.png: Accuracy comparison charts
        - {dataset}/computational_cost.png: Cost accumulation charts
        - Individual trail charts and efficiency files
    """
    # Default values
    if datasets is None:
        datasets = ["dg5_parquet", "pacs_parquet", "drift_domain_net_parquet"]
    
    if trails is None:
        trails = [1]
    
    if verbose:
        print("=" * 60)
        print("EXPERIMENTAL RESULTS ANALYSIS")
        print("=" * 60)
        print(f"Results root: {results_root}")
        print(f"Output directory: {output_dir}")
        print(f"Datasets: {datasets}")
        print(f"Trails: {trails}")
        print("=" * 60)
    
    try:
        # Run the analysis
        summary_df = analyze_experiments(
            results_root=results_root,
            datasets=datasets,
            trails=trails,
            output_dir=output_dir
        )
        
        if verbose:
            print("\n" + "=" * 60)
            print("ANALYSIS COMPLETED SUCCESSFULLY")
            print("=" * 60)
            
            if not summary_df.empty:
                print("\nOverall Summary:")
                print("-" * 40)
                print(summary_df.to_string(index=False))
                
                # Show output structure
                output_path = Path(output_dir)
                if output_path.exists():
                    print(f"\nGenerated files in {output_dir}:")
                    print("-" * 40)
                    for dataset in datasets:
                        dataset_dir = output_path / dataset
                        if dataset_dir.exists():
                            print(f"\n{dataset}/")
                            for file_path in sorted(dataset_dir.iterdir()):
                                if file_path.is_file():
                                    print(f"  {file_path.name}")
            else:
                print("No data found for analysis.")
        
        return summary_df
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def plot_single_dataset(
    results_root: str,
    output_dir: str,
    dataset: str,
    trails: Optional[List[int]] = None,
    verbose: bool = True
):
    """
    Analyze and plot results for a single dataset.
    
    This function provides detailed analysis for a specific dataset, including
    all policy comparisons, trail-specific analysis, and efficiency calculations.
    
    Args:
        results_root: Root directory containing experimental results
        output_dir: Output directory for analysis results and plots
        dataset: Dataset name to analyze (e.g., "dg5_parquet", "pacs_parquet")
        trails: List of trail numbers to include (defaults to [1,2,3,4,5])
        verbose: Whether to print detailed progress information
    
    Examples:
        # Analyze DG5 dataset with all trails
        plot_single_dataset("results", "analysis_dg5", "dg5_parquet")
        
        # Analyze PACS dataset with specific trails
        plot_single_dataset(
            results_root="results",
            output_dir="analysis_pacs",
            dataset="pacs_parquet", 
            trails=[1, 2, 3],
            verbose=False
        )
    
    Generated Files:
        - {dataset}/efficiency.csv: Overall efficiency metrics
        - {dataset}/efficiency_trail_{n}.csv: Trail-specific efficiency
        - {dataset}/accuracy_comparison.png: Policy accuracy comparison
        - {dataset}/accuracy_trail_{n}.png: Individual trail accuracy
        - {dataset}/computational_cost.png: Overall cost comparison
        - {dataset}/computational_cost_trail_{n}.png: Trail-specific costs
    """
    if trails is None:
        trails = [1, 2, 3, 4, 5]
    
    if verbose:
        print("=" * 60)
        print(f"SINGLE DATASET ANALYSIS: {dataset}")
        print("=" * 60)
        print(f"Results root: {results_root}")
        print(f"Output directory: {output_dir}")
        print(f"Trails: {trails}")
        print("=" * 60)
    
    try:
        # Create analyzer instance
        analyzer = ExperimentAnalyzer(Path(results_root))
        
        # Load experiment data
        if verbose:
            print("Loading experiment data...")
        
        experiment_data = analyzer.load_experiment_data([dataset], trails)
        
        if dataset not in experiment_data or not experiment_data[dataset]:
            print(f"No data found for dataset: {dataset}")
            return
        
        policy_data = experiment_data[dataset]
        output_path = Path(output_dir) / dataset
        
        if verbose:
            print(f"Found policies: {list(policy_data.keys())}")
            print("Generating plots...")
        
        # Generate all plots
        analyzer.plot_policy_comparison(policy_data, output_path)
        analyzer.plot_individual_trails(policy_data, output_path)
        analyzer.plot_computational_cost(policy_data, output_path)
        analyzer.plot_individual_trail_costs(policy_data, output_path)
        
        # Calculate efficiency
        if verbose:
            print("Calculating efficiency metrics...")
        
        efficiency_df = analyzer.calculate_efficiency(policy_data)
        trail_efficiency = analyzer.calculate_trail_efficiency(policy_data)
        
        # Save results
        if not efficiency_df.empty:
            # Apply name mapping and formatting
            out_eff_df = efficiency_df.copy()
            out_eff_df['policy'] = out_eff_df['policy'].map(analyzer.map_policy_name)
            out_eff_df['computational_cost'] = out_eff_df['computational_cost'] / 1e9
            out_eff_df = out_eff_df.round(2)
            
            efficiency_file = output_path / "efficiency.csv"
            out_eff_df.to_csv(efficiency_file, index=False)
            
            if verbose:
                print(f"\nEfficiency Results:")
                print("-" * 40)
                print(out_eff_df.to_string(index=False))
                print(f"\nResults saved to: {efficiency_file}")
        
        # Save trail-specific results
        for trail, trail_df in trail_efficiency.items():
            if not trail_df.empty:
                out_trail_df = trail_df.copy()
                out_trail_df['policy'] = out_trail_df['policy'].map(analyzer.map_policy_name)
                out_trail_df['computational_cost'] = out_trail_df['computational_cost'] / 1e9
                out_trail_df = out_trail_df.round(2)
                
                trail_file = output_path / f"efficiency_trail_{trail}.csv"
                out_trail_df.to_csv(trail_file, index=False)
        
        if verbose:
            print("\n" + "=" * 60)
            print("SINGLE DATASET ANALYSIS COMPLETED")
            print("=" * 60)
        
    except Exception as e:
        print(f"Error during single dataset analysis: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def main():
    """Main function to handle command line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze and plot federated learning experimental results",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        '--results_root', type=str, required=True,
        help='Root directory containing experimental results'
    )
    parser.add_argument(
        '--output_dir', type=str, required=True,
        help='Output directory for analysis results and plots'
    )
    
    # Dataset selection
    parser.add_argument(
        '--datasets', type=str, nargs='+',
        default=["dg5_parquet", "pacs_parquet", "drift_domain_net_parquet"],
        help='List of dataset names to analyze'
    )
    parser.add_argument(
        '--single_dataset', type=str,
        help='Analyze only a single dataset (overrides --datasets)'
    )
    
    # Trail selection
    parser.add_argument(
        '--trails', type=int, nargs='+',
        default=[1],
        help='List of trail numbers to include'
    )
    
    # Output options
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress verbose output'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    results_path = Path(args.results_root)
    if not results_path.exists():
        print(f"Error: Results directory not found: {results_path}")
        sys.exit(1)
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    verbose = not args.quiet
    
    # Run analysis
    if args.single_dataset:
        # Single dataset analysis
        plot_single_dataset(
            results_root=args.results_root,
            output_dir=args.output_dir,
            dataset=args.single_dataset,
            trails=args.trails,
            verbose=verbose
        )
    else:
        # All datasets analysis
        plot_all_results(
            results_root=args.results_root,
            output_dir=args.output_dir,
            datasets=args.datasets,
            trails=args.trails,
            verbose=verbose
        )


if __name__ == "__main__":
    main()
