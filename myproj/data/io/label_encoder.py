"""Label Encoder for handling string labels in datasets."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from myproj.common import my_config, setup_logger
from .typing import Meta

logger = setup_logger(__name__, level=my_config["log_level"])


@dataclass
class LabelMapping:
    """Label mapping class for converting between labels and indices.
    
    This class maintains bidirectional mappings between string labels
    and their corresponding integer indices.
    """
    
    label_to_idx: Dict[str, int] = field(default_factory=dict)
    """Mapping from label strings to indices."""
    idx_to_label: Dict[int, str] = field(default_factory=dict)
    """Mapping from indices to label strings."""
    
    @property
    def num_classes(self) -> int:
        """Get the number of classes."""
        return len(self.label_to_idx)
    
    @property
    def labels(self) -> List[str]:
        """Get all labels sorted alphabetically."""
        return sorted(self.label_to_idx.keys())
    
    def add_label(self, label: str) -> int:
        """Add a label and return its index.
        
        Args:
            label: The label string to add
            
        Returns:
            The index assigned to the label
        """
        if label in self.label_to_idx:
            return self.label_to_idx[label]
        
        idx = len(self.label_to_idx)
        self.label_to_idx[label] = idx
        self.idx_to_label[idx] = label
        return idx


class LabelEncoder:
    """Label Encoder for handling string labels in datasets.

    This class provides functionality to encode string labels as integers
    and decode integers back to string labels. It loads the mapping from
    a meta file and handles unknown labels.

    Attributes:
        mapping (LabelMapping): The mapping of labels to indices
        unknown_label (str): The label string for unknown classes
        unknown_label_idx (int): The index for the unknown label

    Example:
        ```python
        data_path = Path("datasets") / "dg5_test3" 
        encoder = LabelEncoder(data_path)
        
        idx = encoder.transform("cat")  # Transform label to index
        label = encoder.inverse_transform(idx)  # Transform index back to label
        ```
    """
    
    def __init__(self, data_path: Path) -> None:
        """Initialize the LabelEncoder.
        
        Args:
            data_path(Path): The path to the dataset directory containing the meta file.
                Meta file should be named "_meta.json".
        """
        self.mapping: Optional[LabelMapping] = None
        self.unknown_label: str = "unknown"
        self.unknown_label_idx: Optional[int] = None
        
        self._load_from_meta(data_path)
        
        logger.debug(f"LabelEncoder initialized with {self.mapping.num_classes} classes.")

    def _load_from_meta(self, data_path: Path) -> None:
        """Load label mapping from meta file.
        
        Args:
            data_path: Path to the dataset directory
            
        Raises:
            FileNotFoundError: If meta file is not found
        """
        meta_path = Path(data_path) / "_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Meta file not found: {meta_path}")
        
        # Load meta from file
        with meta_path.open('r', encoding='utf-8') as f:
            meta = Meta.from_dict(json.load(f))

        # Create label mapping from meta data
        label_to_idx = {key: int(value) for key, value in meta.label_to_idx.items()}
        idx_to_label = {int(key): value for key, value in meta.idx_to_label.items()}

        label_mapping = LabelMapping(
            label_to_idx=label_to_idx,
            idx_to_label=idx_to_label
        )

        logger.debug(f"Loaded label mapping with {len(label_mapping.label_to_idx)} labels from meta data.")

        # Add unknown label if not present
        self.unknown_label_idx = label_mapping.add_label("unknown")
        self.mapping = label_mapping
    
    def transform(self, label: str) -> int:
        """Transform a string label to its corresponding index.
        
        Args:
            label(str): The label to transform
        
        Returns:
            out(int): The index of the label, or unknown_label_idx if not found
        """
        return self.mapping.label_to_idx.get(label, self.unknown_label_idx)
    
    def inverse_transform(self, idx: int) -> str:
        """Transform an index back to its corresponding label.
        
        Args:
            idx(int): The index to transform
        
        Returns:
            out(str): The label corresponding to the index, or "unknown" if not found
        """
        return self.mapping.idx_to_label.get(idx, self.unknown_label)
        

    