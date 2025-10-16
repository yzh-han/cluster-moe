"""Common utility functions for myproj package."""

import csv
from pathlib import Path
from typing import Any, Dict


def append_csv(record: Dict[str, Any], dir: Path, name: str, initial: bool = False) -> None:
    """Append a dictionary record to a CSV file.

    Args:
        record: A dictionary containing the data to write
        dir: The directory where the CSV file will be saved
        name: The name of the CSV file (without extension)
        initial: If True, write headers and overwrite existing file
    """
    dir.mkdir(parents=True, exist_ok=True)  # Ensure the directory exists
    file = (dir / name).with_suffix(".csv")

    # If initial, remove existing file to start fresh
    if initial:
        file.unlink(missing_ok=True)
    
    with file.open("a", newline="") as f:
        writer = csv.writer(f)
        
        # If initial, write header from record keys
        if initial:
            writer.writerow(list(record.keys()))
        
        # Write values, use -1 if key not found and round if numeric
        else:
            writer.writerow([
                round(record.get(key, -2), 4) if isinstance(record.get(key, -1), (int, float)) 
                else record.get(key, "null")
                for key in record.keys()
            ])
