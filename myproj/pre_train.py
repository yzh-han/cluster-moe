"""
Model Pre-training Module

Pretrain models for all experiments for dissertation:
- ResNet8/18 and Cluster-MoE
- dg5
- pacs
- domainnet
"""

from myproj.common import my_config
my_config["log_level"] = "DEBUG"

from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional, Tuple

from myproj.data.io.parquet import ParquetReader
from myproj.data import create_stream_domain_dataset, StreamDomainDataset, ListDataset
from myproj.data import get_train_transform, get_pred_transform
from myproj.models import (
    get_resnet18, get_resnet8, get_hybrid_resnet8, get_hybrid_resnet18)
from myproj.training import Trainer


def pretrain(
    model,
    dataset_name: str = "dg5_parquet",
    sample_size: int = 100,
    img_size: Optional[Tuple[int, int]] = None,
    save_path: Optional[Path] = None,
    epochs: int = 100,
    batch_size: int = 20
) -> None:
    """
    Pre-train a model on a specific dataset.
    
    Args:
        model: Model to be pre-trained
        dataset_name: Name of the dataset to use
        sample_size: Number of samples for training
        img_size: Image size as (width, height)
        save_path: Path to save the pre-trained model
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    # Setup save path
    if save_path is None:
        save_path = Path(my_config["save_root"]) / dataset_name / my_config["pretrain_dir"]
    
    save_path = Path(save_path) / model.__class__.__name__.lower()
    save_path = save_path.with_suffix(".pth")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Pre-training {model.__class__.__name__} on {dataset_name}")
    print(f"Sample size: {sample_size}, Image size: {img_size}")
    print(f"Save path: {save_path}")

    # Load dataset
    parquet_reader = ParquetReader(Path("datasets") / dataset_name)
    domains = parquet_reader.get_domains()
    domain = domains[0]  # Use the first domain for pre-training
    print(f"Using domain: {domain} for pre-training")

    # Create stream dataset
    stream_domain_dataset = create_stream_domain_dataset(
        domain=domain,
        buffer_factor=4,
        parquet_reader=parquet_reader,
    )

    # Create training and validation datasets
    train_data = [stream_domain_dataset.get_one() for _ in range(sample_size)]
    val_data = [stream_domain_dataset.get_one() for _ in range(round(sample_size * 0.2))]
    
    dataset = ListDataset(train_data, get_pred_transform(img_size=img_size))
    valset = ListDataset(val_data, get_pred_transform(img_size=img_size))

    # Create data loaders
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    # Initialize trainer
    trainer = Trainer(model=model)

    # Train the model
    print("Starting pre-training...")
    trainer.fit(
        train_loader,
        val_loader,
        epochs=epochs,
        mu_start=0,
        mu_end=0,
    )

    # Save the model
    trainer.save_model(save_path)
    print(f"Pre-training completed. Model saved to: {save_path}")


def get_pretrain_configs():
    """
    Get pre-defined pre-training configurations.
    
    Returns:
        List of tuples containing (dataset_name, model, img_size)
    """
    return [
        ("dg5_parquet", get_resnet8(num_classes=10), None),
        ("dg5_parquet", get_hybrid_resnet8(num_classes=10), None),
        ("pacs_parquet", get_resnet18(num_classes=7, pretrain=True), (224, 224)),
        ("pacs_parquet", get_hybrid_resnet18(num_classes=7, pretrain=True), (224, 224)),
        ("drift_domain_net_parquet", get_resnet18(num_classes=7, pretrain=True), (224, 224)),
        ("drift_domain_net_parquet", get_hybrid_resnet18(num_classes=7, pretrain=True), (224, 224)),
        
        # Quick test configurations
        ("example_parquet", get_resnet8(num_classes=10), None),
        ("example_parquet", get_hybrid_resnet8(num_classes=10), None),
    ]


if __name__ == "__main__":
    # Pre-training configuration
    configs = get_pretrain_configs()
    
    # Select which configuration to run (change index as needed)
    for pretrain_idx in range(len(configs)):
        dataset_name, model, img_size = configs[pretrain_idx]

        if not (Path("datasets") / dataset_name).exists(): continue

        print(f"Running pre-training configuration {pretrain_idx}")
        print(f"Dataset: {dataset_name}, Model: {model.__class__.__name__}")
        
        pretrain(
            model=model,
            dataset_name=dataset_name,
            sample_size=my_config["pretrain_sample_size"],
            img_size=img_size,
            save_path=Path("pretrain") / dataset_name
        )