"""Type definitions for data I/O operations."""

from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field


@dataclass
class Meta:
    """Metadata for datasets saved in parquet format.
     
    This class contains all metadata information about a dataset,
    including domain information, label mappings, and data statistics.
    
    Attributes:
        domain(List[str]): List of domain names in the dataset
        label(List[str]): List of label names in the dataset
        label_to_idx(Dict[str, int]): Mapping from label strings to indices
        idx_to_label(Dict[int, str]): Mapping from indices to label strings
        shape(Dict[str, tuple]): Image shape for each domain {domain: (height, width, channels)}
        dtype(str): Data type of the images (e.g., 'uint8', 'float32')
        total_samples(int): Total number of samples across all domains and labels
    
    Example:
        ```python
        meta = Meta.from_dict({
            "domain": ["domain1", "domain2"],
            "label": ["label1", "label2"],
            "label_to_idx": {"label1": 0, "label2": 1},
            "idx_to_label": {"0": "label1", "1": "label2"},
            "shape": {"domain1": (224, 224, 3), "domain2": (224, 224, 3)},
            "dtype": "uint8",
            "total_samples": 1000
        })
        ```
    """

    domain: List[str] = field(default_factory=list)
    """List of domains in the dataset."""
    
    label: List[str] = field(default_factory=list)
    """List of labels in the dataset."""
    
    label_to_idx: Dict[str, int] = field(default_factory=dict)  
    """Mapping from label strings to indices."""
    
    idx_to_label: Dict[int, str] = field(default_factory=dict)
    """Mapping from indices to label strings."""

    shape: Dict[str, tuple] = field(default_factory=dict)
    """Shape of images for each domain: {domain: (height, width, channels)}."""

    dtype: Optional[str] = None
    """Data type of the images (e.g., 'uint8', 'float32')."""
    
    total_samples: int = 0
    """Total number of samples in the dataset."""

    def to_dict(self) -> Dict[str, Any]:
        """Convert the Meta object to a dictionary.
        
        Returns:
            Dictionary representation of the Meta object
        """
        return {
            "domain": self.domain,
            "label": self.label,
            "label_to_idx": self.label_to_idx,
            "idx_to_label": {str(k): v for k, v in self.idx_to_label.items()},
            "shape": self.shape,
            "dtype": self.dtype,
            "total_samples": self.total_samples
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Meta':
        """Create a Meta object from a dictionary.
        
        Args:
            data: Dictionary containing metadata
        
        Returns:
            Meta object initialized with the provided data
        """
        return cls(
            domain=data.get("domain", []),
            label=data.get("label", []),
            label_to_idx={k: int(v) for k, v in data.get("label_to_idx", {}).items()},
            idx_to_label={int(k): v for k, v in data.get("idx_to_label", {}).items()},
            shape=data.get("shape", {}),
            dtype=data.get("dtype"),
            total_samples=data.get("total_samples", 0)
        )

