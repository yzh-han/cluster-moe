"""Dataset classes for streaming domain data."""

import pickle
import random
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import torch
from torchvision.transforms import transforms as T
from PIL import Image

from .io import ParquetReader, LabelEncoder
from .transforms import get_transform


@dataclass
class ListDataset:
    """A simple dataset class that holds a list of (data, label) tuples.
    
    This class provides a basic PyTorch-compatible dataset interface
    for in-memory data storage.
    """
    
    data_list: List[Tuple[Any, int]] = None
    """List of (data, label) tuples."""
    transform: Optional[T.Compose] = None
    """Transformation to apply to the data."""
    
    def __len__(self) -> int:
        """Return the total number of samples."""
        return len(self.data_list)
    
    def __getitem__(self, idx: int) -> Tuple[Any, int]:
        """Get a sample by index.
        
        Args:
            idx: Sample index (0 <= idx < len(self))
            
        Returns:
            Tuple of (transformed_data, label)
        """
        item = self.data_list[idx]
        img, label = item

        # Apply transformation if provided
        if self.transform:
            img = self.transform(img)

        return img, label

@dataclass
class StreamDomainDatasetConfig:
    """Configuration for StreamDomainDataset.
    
    This class holds all configuration parameters needed to create
    a streaming domain dataset.
    """
    
    buffer_factor: int = 4
    """Factor, each label will be buffered sby this factor."""
    data_path: Optional[Path] = None
    """Path to the dataset directory."""
    parquet_reader: Optional[ParquetReader] = None
    """Parquet reader instance."""

    # Optional components [if None to use defaults]
    encoder: Optional[LabelEncoder] = None
    """Label encoder instance."""
    transform: Optional[T.Compose] = None
    """Data transformation pipeline."""

    def __post_init__(self) -> None:
        """Post-initialization validation and setup."""
        # Validate data_path
        if self.data_path is None:
            raise ValueError("Data path must be provided")
        
        self.data_path = Path(self.data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path {self.data_path} does not exist")
        if not self.data_path.is_dir():
            raise NotADirectoryError(f"Data path {self.data_path} is not a directory")
        
        # Validate parquet_reader
        if self.parquet_reader is None:
            raise ValueError("ParquetReader must be provided")
        
        # Set default encoder if not provided
        if self.encoder is None:
            self.encoder = self.parquet_reader.get_label_encoder()

        # Set default transform if not provided, transform ndarray to PIL Image
        if self.transform is None:
            self.transform = get_transform()
    
class StreamDomainDataset:
    """A dataset class for streaming data from a specific domain.

    This class is designed to handle large datasets that are stored in Parquet format.

    Provides a interface to get data from 1 domain of through given ParquetReader.

    Methods:
    ```python
        stream_domain_dataset: StreamDomainDataset
        x, y = stream_domain_dataset.get_one() 
        # Raises: StopIteration: If no more data is available.
    ```
    """
    
    def __init__(
        self,
        domain: str,
        config: StreamDomainDatasetConfig,
    ) -> None:
        """Initialize the StreamDomainDataset.

        Args:
            domain(str): The domain of the dataset
            config(StreamDomainDatasetConfig): Configuration for the dataset
        """
        self.domain: str = domain
        self.config: StreamDomainDatasetConfig = config

        # State variables
        self.readers: List[ParquetReader] = []
        """Parquet readers for each label in the domain dataset."""
        self.buffer: Deque[Tuple[Any, int]] = deque()
        """Buffer to hold data samples."""

        self._post_init__()

    def _post_init__(self) -> None:
        """Initialize readers for all labels."""
        self.readers = [
            self.config.parquet_reader.get_reader(
                self.domain, label, batch_size=self.config.buffer_factor)
            for label in self.config.parquet_reader.get_labels()
        ]


    def _fill_buffers(self) -> None:
        """Fill the buffer with data from all readers.

        Raises:
            StopIteration: If no more data is available from the readers
        """
        buffer = []
        for reader in self.readers:
            data = next(reader).to_pydict()
            xs = [pickle.loads(x) for x in data['image']]
            xs = [self.config.transform(x) for x in xs]
            ys = [self.config.encoder.transform(y) for y in data['label']]

            buffer += list(zip(xs, ys))

        # Shuffle the buffer to ensure random order
        random.shuffle(buffer)
        # Extend the deque with new data (deque += extend)
        self.buffer.extend(buffer)
    
    def get_one(self) -> Tuple[Image.Image, int]:
        """Get a single sample from the dataset.

        Returns:
            out(Tuple[Image.Image, int]): Tuple containing the x[PIL Image] and its encoded label[int]
        
        Raises:
            StopIteration: If the buffer is empty and no more data can be filled
        """
        # If buffer is empty, fill it
        if len(self.buffer) <= 0:
            self._fill_buffers()        
        
        return self.buffer.popleft()

def create_stream_domain_dataset(
    domain: str,
    buffer_factor: int,
    parquet_reader: ParquetReader,
) -> StreamDomainDataset:
    """Create a StreamDomainDataset instance.

    Args:
        domain(str): The domain of the dataset
        buffer_factor(int): The factor how many samples to buffer for each label
        parquet_reader(ParquetReader): ParquetReader instance for data access

    Returns:
        out(StreamDomainDataset): A StreamDomainDataset instance
    """
    config = StreamDomainDatasetConfig(
        buffer_factor=buffer_factor,
        data_path=parquet_reader.data_path,
        parquet_reader=parquet_reader,
    )
    
    sample_count = config.parquet_reader.count_samples(domain)  # Ensure the reader is initialized with the domain
    print(f"Creating StreamDomainDataset for domain: {domain} with sample count: {sample_count}")
    
    return StreamDomainDataset(domain, config)