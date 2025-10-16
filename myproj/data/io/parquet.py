"""Parquet data I/O module"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Iterator, Tuple
from dataclasses import dataclass, field
import pickle

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds

from myproj.common import setup_logger, my_config
from .label_encoder import LabelEncoder
from .typing import Meta

logger = setup_logger(__name__, level=my_config["log_level"])


@dataclass
class ParquetSchema:
    """Parquet schema definition for dataset storage.
    
    This class defines the field names and schema structure
    for storing image data in Parquet format.
    """

    image_field: str = "image"
    """Field name for image data (stored as binary of ndarray via pickle)."""
    domain_field: str = "domain"
    """Field name for domain."""
    label_field: str = "label"
    """Field name for label."""
    
    def to_arrow_schema(self) -> pa.Schema:
        """Convert to PyArrow schema.
        
        Returns:
            PyArrow schema for the dataset
        """
        return pa.schema([
            (self.image_field, pa.binary()),
            (self.domain_field, pa.string()),
            (self.label_field, pa.string()),
        ])


@dataclass
class ConversionConfig:
    """Configuration for Parquet dataset conversion.
    
    This class holds all parameters needed to convert
    a dataset from raw format to Parquet format.
    """

    source_dir: Path
    """Source directory containing the dataset."""
    target_dir: Path
    """Target directory to save the Parquet files."""
    batch_size: int = 1000
    """Batch size for writing Parquet files."""
    schema: ParquetSchema = field(default_factory=ParquetSchema)
    """Schema for the Parquet files."""
    compression: str = "snappy"
    """Compression method for Parquet files."""
    
    def __post_init__(self) -> None:
        """Ensure paths are Path objects."""
        self.source_dir = Path(self.source_dir)
        self.target_dir = Path(self.target_dir)


class ParquetWriter:
    """Parquet data writer for converting datasets to Parquet format.

    This class handles the conversion of image datasets from directory structure
    to Parquet format with proper partitioning and metadata management.

    Methods:
    ```python
        # convert_dataset: Convert dataset from source directory to Parquet format.
        conversion_config = ConversionConfig(
            source_dir=Path("datasets") / "dg5",
            target_dir=Path("datasets") / "dg5_parquet",
            batch_size=1000,
        )
        parquet_writer = ParquetWriter(conversion_config)
        parquet_writer.convert_dataset()
    ```
    """
    
    def __init__(self, config: ConversionConfig) -> None:
        """Initialize the ParquetWriter.
        
        Args:
            config: Configuration for the conversion process
        """
        self.config: ConversionConfig = config
        self.schema: pa.Schema = config.schema.to_arrow_schema()
        
        # Create target directory if it does not exist
        self.config.target_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize metadata
        self.meta: Meta = Meta()
        
        self.buffer = []
        self.count = 0
        
        logger.info(f"ParquetWriter initialized: {config.source_dir} -> {config.target_dir}")
    
    def convert_dataset(self) -> None:
        """Convert dataset from source directory to Parquet format.
        
        This method:
        1. Scans the source directory to collect domains and labels and updates self.meta
        2. Processes each domain and label directory, and updates self.meta dtype and shape
        3. Converts images -> ndarry -> pickle bytes and writes them to Parquet files
           (partitioned by domain and label)
        4. Saves metadata to a JSON file
        """
        logger.info("Starting dataset conversion...")
        
        # Scan dataset structure, and collect domains and labels, label mapping
        self._scan_structure()
        
        # Convert images to Parquet format
        for domain_path in sorted(self.config.source_dir.iterdir()):
            if not domain_path.is_dir():
                continue
            
            domain = domain_path.name
            logger.info(f"Processing domain: {domain}")
            
            for label_path in sorted(domain_path.iterdir()):
                if not label_path.is_dir():
                    continue
                
                label = label_path.name
                self._process_label_dir(domain, label, label_path)
        
        # write any remaining records in the buffer
        if self.buffer:
            self._flush_buffer()
        
        # save metadata
        self._save_metadata()
        
        logger.info(f"Conversion complete. Total samples: {self.count}")
    
    def _scan_structure(self):
        """
        Scan the source directory to collect domains and labels.
        
        Updates the metadata:
        - `self.meta.domain`: List of unique domains found in the dataset.
        - `self.meta.label`: List of unique labels found in the dataset.
        - `self.meta.label_to_idx`: Mapping from label names to indices.
        - `self.meta.idx_to_label`: Mapping from indices to label names.
        """
        domains = set()
        labels = set()
        
        for domain_path in self.config.source_dir.iterdir():
            if domain_path.is_dir():
                domains.add(domain_path.name)
                
                for label_path in domain_path.iterdir():
                    if label_path.is_dir():
                        labels.add(label_path.name)
        
        # record domains and labels in metadata
        self.meta.domain = sorted(list(domains))
        self.meta.label = sorted(list(labels))
        
        # create label mappings
        for idx, label in enumerate(self.meta.label):
            self.meta.label_to_idx[label] = idx
            self.meta.idx_to_label[int(idx)] = label
        
        logger.info(f"Found {len(domains)} domains and {len(labels)} labels")
    
    def _process_label_dir(self, domain: str, label: str, label_path: Path):
        """
        process a single label directory.
        1. Reads images from the label directory.
        2. [update self.meta] dtype and shape if not set
        3. Converts images to numpy arrays.
        4. Serializes images to bytes using pickle.
        5. Adds records to the buffer.
        6. Flushes the buffer to Parquet files when batch size is reached.
        """
        for file_path in label_path.iterdir():
            if not file_path.is_file():
                continue
            
            if file_path.suffix.lower() not in ['.jpg', '.jpeg', '.png', '.bmp']:
                continue
            
            try:
                # 1. read image and convert to numpy array
                image = Image.open(file_path)
                image_array = np.array(image)
                
                # [reocrd metadata, dtype, shape]
                if self.meta.dtype is None:
                    self.meta.dtype = str(image_array.dtype)
                
                if domain not in self.meta.shape:
                    self.meta.shape[domain] = image_array.shape
                
                # 2. serialize image to bytes using pickle
                image_bytes = pickle.dumps(image_array)
                
                # 3. add record to buffer
                self.buffer.append({
                    self.config.schema.image_field: image_bytes,
                    self.config.schema.domain_field: domain,
                    self.config.schema.label_field: label,
                })
                
                self.count += 1
                
                # 4. check reached batch size, flush buffer to Parquet file
                if len(self.buffer) >= self.config.batch_size:
                    self._flush_buffer()
                
                # [logging progress]
                if self.count % 1000 == 0:
                    logger.debug(f"Processed {self.count} images")
                    
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
    
    def _flush_buffer(self):
        """
        Flush the current buffer to Parquet files.
        
        Handles:
        - Creating a PyArrow RecordBatch from the buffer.
        - Writing the batch to a Parquet file.
        - Automatically partitioning by domain and label.
        - Clearing the buffer after writing.
        """
        if not self.buffer:
            return
        
        # 1. create a RecordBatch from the buffer
        batch = pa.RecordBatch.from_pylist(self.buffer, schema=self.schema)
        table = pa.Table.from_batches([batch])
        
        # 2. write to Parquet file with partitioning
        pq.write_to_dataset(
            table,
            root_path=str(self.config.target_dir),
            partition_cols=[
                self.config.schema.domain_field,
                self.config.schema.label_field
            ],
            compression=self.config.compression
        )
        
        
        logger.debug(f"Flushed {len(self.buffer)} records")

        # 3. clear the buffer
        self.buffer.clear()
    
    def _save_metadata(self):
        """
        Save metadata to a JSON file.
        - Includes domains, labels, label mappings, and total sample count.
        - Saves to `_meta.json` in the target directory.
        """
        self.meta.total_samples = self.count
        
        meta_path = self.config.target_dir / "_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta.to_dict(), f, ensure_ascii=False, indent=2)
        
        logger.info(f"Metadata saved to {meta_path}")


class ParquetReader:
    """Parquet data reader for loading datasets from Parquet format.

    This class provides methods to read data from Parquet datasets with
    support for filtering by domain and label, batch processing, and
    statistics collection.

    Attributes:
        meta (Meta): Managed metadata for the dataset.
        dataset (ds.Dataset): Managed Parquet dataset.
        encoder (LabelEncoder): Label encoder for the dataset.

    Methods:
        get_label_encoder() -> LabelEncoder:
            Get the label encoder for the dataset.
        get_domain_readers(domain: str) -> Dict[str, Dict[str, Any]]:
            Get readers for a specific domain with all labels.
        get_reader(domain: Optional[str], label: Optional[str], batch_size: int) -> pa.RecordBatchReader:
            Get a reader for the dataset with optional filters.
        count_samples(domain: Optional[str] = None, label: Optional[str] = None) -> int:
            Count samples size in the dataset with optional filters.
        get_statistics() -> Dict[str, Any]:
            Get dataset statistics including total samples, domains, labels, and counts.

    Examples:
        ```python
        parquet_reader = ParquetReader(data_path=Path("datasets") / "dg5_parquet")

        domains = parquet_reader.get_domains()
        reader = parquet_reader.get_reader(domain="domain1", label="label1")
        data: Dict[str, Any] = next(reader).to_pydict()
        # data = {
        #     "image": [b'...'],  # list of image bytes
        #     "domain": ["domain1"],
        #     "label": ["label1"]
        # }
        ```
    """
    
    def __init__(self, data_path: Path) -> None:
        """Initialize the ParquetReader.
        
        Args:
            data_path: Path to the dataset directory
            
        Raises:
            ValueError: If data path doesn't exist or metadata file is missing
        """
        self.data_path = Path(data_path)
        
        # Validate path
        if not self.data_path.exists():
            raise ValueError(f"Data path does not exist: {self.data_path}")
        if not (self.data_path / "_meta.json").exists():
            raise ValueError(f"Metadata file not found in {self.data_path}")
        
        # Load metadata
        self.meta: Meta = self._load_metadata()
        
        # Load the Parquet dataset
        self.dataset = ds.dataset(
            str(self.data_path),
            format="parquet",
            partitioning=ds.partitioning(
                schema=pa.schema([
                    ("domain", pa.string()),
                    ("label", pa.string())
                ]),
                flavor="hive"
            )
        )

        self.encoder: LabelEncoder = LabelEncoder(self.data_path)
        
        logger.info(f"ParquetReader initialized: {data_path}")
    
    def _load_metadata(self) -> Dict[str, Any]:
        """load metadata from JSON file"""
        meta_path = self.data_path / "_meta.json"
        
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            return Meta.from_dict(meta)
    
    def get_label_encoder(self) -> LabelEncoder:
        """
        Get the label encoder for the dataset.
        
        Returns:
            LabelEncoder: The label encoder instance.
        """
        return self.encoder

    def get_domains(self) -> List[str]:
        """
        Get all unique domains in the dataset.
        
        Returns:
            List[str]: A list of domain names.
        """
        return self.meta.domain

    def get_labels(self) -> List[str]:
        """
        Get all unique labels in the dataset.
        
        Returns:
            List[str]: A list of label names.
        """
        return self.meta.label
    
    def get_reader(
        self,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        batch_size: int = 1
    ) -> pa.RecordBatchReader:
        """
        Get a reader for the dataset with optional filters.
        
        usage:
        ```python
        reader = parquet_reader.get_reader(domain="domain1", label="label1")
        data: Dict[str: Any] = next(reader).to_pydict()
        # data = {
        #     "image": [b'...'],  # list of image bytes
        #     "domain": ["domain1"],
        #     "label": ["label1"]
        # }
        """

        scanner = self._get_scanner(
            domain=domain, label=label, batch_size=batch_size)
        
        return scanner.to_reader()
    
    def count_samples(
        self,
        domain: Optional[str] = None,
        label: Optional[str] = None
    ) -> int:
        """Count samples size in the dataset with optional filters"""
        scanner = self._get_scanner(domain=domain, label=label)
        return scanner.count_rows()
    
    def _get_scanner(
        self,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        batch_size: int = 1
    ) -> ds.Scanner:
        """get a scanner for the dataset with optional filters"""

        # create filters based on domain and label
        filters = []
        if domain:
            filters.append(ds.field("domain") == domain)
        if label:
            filters.append(ds.field("label") == label)
        
        filter_expr = None
        if filters:
            filter_expr = filters[0]
            for f in filters[1:]:
                filter_expr = filter_expr & f
        
        # create the scanner with filters and batch size
        return self.dataset.scanner(
            columns=["image", "domain", "label"],
            filter=filter_expr,
            batch_size=batch_size
        )

    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get dataset statistics.

        Returns:
            out (Dict[str, Any]):
            ```python
            {
                "total_samples": int,  # total number of samples
                "domains": List[str],  # list of domains
                "labels": List[str],   # list of labels
                "domain_counts": Dict[str, int],  # counts of samples per domain
                "label_counts": Dict[str, int]    # counts of samples per label
            }
            ```
        """
        stats = {
            "total_samples": self.meta.total_samples,
            "domains": self.meta.domain,
            "labels": self.meta.label,
            "domain_counts": {},
            "label_counts": {}
        }
        
        # Count samples per domain
        for domain in stats["domains"]:
            stats["domain_counts"][domain] = self.count_samples(domain=domain)
        
        # Count samples per label
        for label in stats["labels"]:
            stats["label_counts"][label] = self.count_samples(label=label)
        
        return stats


def convert_to_parquet(
    source_dir: str,
    target_dir: str,
    batch_size: int = 1000
):
    """
    Convert dataset from source directory to Parquet format.

    1. Sets up the `ParquetSchema`.
    2. Creates `ConversionConfig`.
    3. Creat the `ParquetWriter` with the conversion config.

    Args:
        source_dir (str): Source directory containing the dataset.
        target_dir (str): Target directory to save the Parquet files.
        batch_size (int): Batch size for writing Parquet files.
    """
    # 1. set up the parquet schema
    schema = ParquetSchema()

    # 2. create the conversion config
    config = ConversionConfig(
        source_dir=Path(source_dir),
        target_dir=Path(target_dir),
        batch_size=batch_size,
        schema=schema,
    )
    
    # 3. create the ParquetWriter and convert the dataset
    writer = ParquetWriter(config)
    writer.convert_dataset()


def load_parquet_dataset(data_path: str) -> ParquetReader:
    """create a ParquetReader for the dataset at the given path."""
    return ParquetReader(Path(data_path))