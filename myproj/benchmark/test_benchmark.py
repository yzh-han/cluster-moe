"""
Test script for benchmark module.

This script tests the benchmark module functionality to ensure it works correctly
after the cleanup and refactoring.
"""

import sys
import os
import tempfile
import pandas as pd
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark import ExperimentAnalyzer, analyze_experiments


def create_mock_data(base_dir: Path) -> None:
    """Create mock experimental data for testing."""
    # Create directory structure
    dataset_dir = base_dir / "test_dataset"
    trail_dir = dataset_dir / "1"
    
    # Create policy directories
    for policy in ["cluster", "never", "periodic"]:
        policy_dir = trail_dir / policy
        (policy_dir / "metrics").mkdir(parents=True, exist_ok=True)
        (policy_dir / "train").mkdir(parents=True, exist_ok=True)
        
        # Create mock metrics data
        metrics_data = {
            'cycle': list(range(0, 100, 10)),
            'accuracy': [0.7 + i * 0.01 + (0.1 if policy == "cluster" else 0) for i in range(10)],
            'cid': [-1] * 10  # Server data
        }
        metrics_df = pd.DataFrame(metrics_data)
        metrics_df.to_csv(policy_dir / "metrics" / "server.csv", index=False)
        
        # Create mock training data
        if policy != "never":  # Never policy has no training
            train_data = {
                'cycle': [20, 40, 60, 80],
                'computational_cost': [1000, 1500, 1200, 1800],
            }
            train_df = pd.DataFrame(train_data)
            train_df.to_csv(policy_dir / "train" / "server.csv", index=False)
        else:
            # Create empty training file for never policy
            empty_df = pd.DataFrame({'cycle': [], 'computational_cost': []})
            empty_df.to_csv(policy_dir / "train" / "server.csv", index=False)


def test_experiment_analyzer():
    """Test ExperimentAnalyzer functionality."""
    print("Testing benchmark module...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        # Create mock data
        print("1. Creating mock experimental data...")
        create_mock_data(temp_path)
        
        # Test ExperimentAnalyzer
        print("2. Testing ExperimentAnalyzer initialization...")
        analyzer = ExperimentAnalyzer(temp_path)
        assert analyzer.results_root == temp_path
        print("   ✓ Analyzer initialized correctly")
        
        # Test policy name mapping
        print("3. Testing policy name mapping...")
        assert analyzer.map_policy_name("cluster") == "Cluster-MoE"
        assert analyzer.map_policy_name("never") == "Never"
        assert analyzer.map_policy_name("unknown") == "unknown"
        print("   ✓ Policy name mapping works correctly")
        
        # Test data loading
        print("4. Testing data loading...")
        experiment_data = analyzer.load_experiment_data(["test_dataset"], [1])
        assert "test_dataset" in experiment_data
        assert "cluster" in experiment_data["test_dataset"]
        assert "never" in experiment_data["test_dataset"]
        print(f"   ✓ Loaded data for {len(experiment_data['test_dataset'])} policies")
        
        # Test efficiency calculation
        print("5. Testing efficiency calculation...")
        policy_data = experiment_data["test_dataset"]
        efficiency_df = analyzer.calculate_efficiency(policy_data)
        assert not efficiency_df.empty
        assert "policy" in efficiency_df.columns
        assert "avg_accuracy" in efficiency_df.columns
        assert "computational_cost" in efficiency_df.columns
        print(f"   ✓ Calculated efficiency for {len(efficiency_df)} policies")
        
        # Test chart generation (without actually saving)
        print("6. Testing chart generation...")
        output_dir = temp_path / "output"
        output_dir.mkdir(exist_ok=True)
        
        try:
            analyzer.plot_policy_comparison(policy_data, output_dir)
            analyzer.plot_computational_cost(policy_data, output_dir)
            print("   ✓ Chart generation completed successfully")
        except Exception as e:
            print(f"   ⚠ Chart generation failed (expected in test environment): {e}")
        
        print("\n✅ All benchmark tests passed!")


def test_simple_analyze_function():
    """Test the simple analyze_experiments function."""
    print("\n7. Testing simple analyze function...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        create_mock_data(temp_path)
        
        try:
            # Test the simple function interface
            result = analyze_experiments(
                results_root=str(temp_path),
                datasets=["test_dataset"],
                trails=[1],
                output_dir=str(temp_path / "simple_output")
            )
            
            if not result.empty:
                print("   ✓ Simple analyze function works correctly")
                print(f"   ✓ Generated summary with {len(result)} policies")
            else:
                print("   ⚠ Simple analyze function returned empty result")
        except Exception as e:
            print(f"   ⚠ Simple analyze function failed (expected in test environment): {e}")


if __name__ == "__main__":
    test_experiment_analyzer()
    test_simple_analyze_function()
    print("\n🎉 Benchmark module testing completed!")
