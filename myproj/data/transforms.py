"""Image transformation utilities for myproj package."""

from typing import Tuple, Optional
import torch
from torchvision.transforms import transforms as T
from PIL import Image


def get_transform() -> T.Compose:
    """Basic transformation pipeline for image preprocessing.
    
    For transform ndarrays in parquet files to PIL Images.

    Returns:
        Basic transform that converts arrays to PIL Images
    """
    return T.Compose([
        T.ToPILImage(),  # Transform ndarray to PIL Image (H x W x C)
    ])


def get_pred_transform(img_size: Optional[Tuple[int, int]] = None) -> T.Compose:
    """Get the transformation pipeline for prediction/inference.
    
    Args:
        img_size: The target size for resizing the image.
            If None, the default size (28, 28) will be used.
            
    Returns:
        Transform to tensor for prediction.
    """
    if img_size is None:
        img_size = (28, 28)
    
    return T.Compose([
        T.Resize(img_size),  # Resize to target size
        T.ToTensor(),  # Convert to C×H×W (float32) Tensor, normalize to [0,1]
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # ImageNet normalization
    ])


def get_train_transform(img_size: Optional[Tuple[int, int]] = None) -> T.Compose:
    """Get the transformation pipeline for training images with data augmentation.
    
    Args:
        img_size: The target size for resizing the image.
            If None, the default size (28, 28) will be used.
            
    Returns:
        Transform pipeline for training with augmentation
    """
    if img_size is None:
        img_size = (28, 28)

    return T.Compose([
        T.RandomResizedCrop(img_size),  # Random crop and resize
        T.RandomHorizontalFlip(),  # Random horizontal flip with 50% probability
        T.RandomRotation(15),  # Random rotation with a maximum of 15 degrees
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # Random color jitter
        T.ToTensor(),  # Convert to C×H×W (float32) Tensor, normalize to [0,1]
        T.RandomErasing(p=0.5),  # Random erasing with 50% probability
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # ImageNet normalization
    ])


def get_inverse_transform() -> T.Compose:
    """Get inverse transform to convert tensor back to PIL Image.
    
    Returns:
        Transform that denormalizes and converts tensor to PIL Image
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    # Denormalize: new_mean = [-mu/std], new_std = [1/std]
    inv_normalize = T.Normalize(
        mean=[-m/s for m, s in zip(mean, std)],
        std=[1/s for s in std]
    )
    
    return T.Compose([
        inv_normalize,  # (C,H,W), float, approximately back to [0,1]
        T.ToPILImage(),  # Convert to PIL Image
    ])

def tensor_to_img(tensor: torch.Tensor) -> Image.Image:
    """Convert tensor to PIL Image.
    
    Args:
        tensor: Input tensor
        
    Returns:
        PIL Image
    """
    return get_inverse_transform()(tensor)