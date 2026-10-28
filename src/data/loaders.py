from pathlib import Path
from src.data.dataset import PolypDataset
from src.data.transforms import (
    get_train_transform,
    get_val_transform
)
from torch.utils.data import DataLoader

import torch

def create_dataloaders(
    image_dir,
    mask_dir,
    split_dir,
    batch_size = 8,
    img_size = 352,
    num_workers = 2,
    seed = 42
):
    split_dir = Path(split_dir)

    # Khởi tạo transforms
    train_transform = get_train_transform(img_size)
    val_transform = get_val_transform(img_size)

    # Khởi tạo ba Dataset
    train_dataset = PolypDataset(
        image_dir = image_dir,
        mask_dir = mask_dir,
        split_file = split_dir / "train.txt",
        transform = train_transform
    )

    val_dataset = PolypDataset(
        image_dir = image_dir,
        mask_dir = mask_dir,
        split_file = split_dir / "val.txt",
        transform = val_transform
    )

    test_dataset = PolypDataset(
        image_dir = image_dir,
        mask_dir = mask_dir,
        split_file = split_dir / "test.txt",
        transform = val_transform
    )

    # Tạo generator để cố định thứ tự shuffle
    generator = torch.Generator()
    generator.manual_seed(seed)

    # Tạo DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size = batch_size,
        shuffle = True,
        num_workers = num_workers,
        pin_memory = torch.cuda.is_available(),
        generator = generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size = batch_size,
        shuffle = False,
        num_workers = num_workers,
        pin_memory = torch.cuda.is_available(),
        generator = generator
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size = batch_size,
        shuffle = False,
        num_workers = num_workers,
        pin_memory = torch.cuda.is_available(),
        generator = generator
    )

    return train_loader, val_loader, test_loader