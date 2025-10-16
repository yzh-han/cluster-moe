#!/usr/bin/env python3
"""
Simple Dataset to Parquet Converter

Convert datasets to Parquet format using existing ParquetWriter.

Examples:
    # Command line usage
    # python -m myproj.convert_dataset <source_dir> <target_dir> [--batch_size <size>]

    python -m myproj.convert_dataset datasets/example datasets/example_parquet
    python -m myproj.convert_dataset datasets/example datasets/example_parquet --batch_size 500
"""

import argparse
from pathlib import Path

from myproj.data.io.parquet import ParquetWriter, ConversionConfig, ParquetSchema


def convert_dataset(source_dir: str, target_dir: str, batch_size: int = 1000):
    """
    Convert a dataset to Parquet format.
    
    Args:
        source_dir: Source dataset directory
        target_dir: Target Parquet directory  
        batch_size: Processing batch size
    
    Examples:
        # Basic conversion
        convert_dataset("datasets/dg5", "datasets/dg5_parquet")
        
        # Custom batch size
        convert_dataset("datasets/pacs", "datasets/pacs_parquet", batch_size=500)
        
        # Convert multiple datasets
        datasets = ["dg5", "pacs", "domain_net"]
        for name in datasets:
            source = f"datasets/{name}"
            target = f"datasets/{name}_parquet"
            convert_dataset(source, target)
    
    Output structure:
        target_dir/
        ├── meta.json              # Dataset metadata
        ├── domain_mnist/
        │   ├── label_0.parquet   # Data grouped by label
        │   ├── label_1.parquet
        │   └── ...
        ├── domain_mnist_m/
        └── ...
    """
    print(f"Converting {source_dir} -> {target_dir}")
    
    # Create schema and config
    schema = ParquetSchema()
    config = ConversionConfig(
        source_dir=Path(source_dir),
        target_dir=Path(target_dir),
        batch_size=batch_size,
        schema=schema
    )
    
    # Convert
    writer = ParquetWriter(config)
    writer.convert_dataset()
    
    print(f"Conversion completed: {target_dir}")


def main():
    """
    Main function with command line interface.
    
    Examples:
        # Basic conversion
        python convert_dataset.py datasets/dg5 datasets/dg5_parquet
        
        # With custom batch size
        python convert_dataset.py datasets/pacs datasets/pacs_parquet --batch_size 500
        
        # Convert large dataset with smaller batches
        python convert_dataset.py datasets/domain_net datasets/domain_net_parquet --batch_size 200
    """
    parser = argparse.ArgumentParser(description="Convert dataset to Parquet format")
    parser.add_argument("source", help="Source dataset directory")
    parser.add_argument("target", help="Target Parquet directory")
    parser.add_argument("--batch_size", type=int, default=1000, help="Batch size")
    
    args = parser.parse_args()
    
    convert_dataset(args.source, args.target, args.batch_size)


if __name__ == "__main__":
    main()
