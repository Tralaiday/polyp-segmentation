from pathlib import Path
from src.data.dataset import PolypDataset
from src.data.transforms import (
    get_train_transform,
    get_val_transform
)
from src.utils.seed import create_generator, seed_worker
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

    # Tạo DataLoader, đảm bảo trạng thái độc lập và tái sử dụng được
    train_loader = DataLoader(
        train_dataset,
        batch_size = batch_size,
        shuffle = True,
        num_workers = num_workers,
        pin_memory = torch.cuda.is_available(),
        generator = create_generator(seed),
        worker_init_fn = seed_worker
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size = batch_size,
        shuffle = False,
        num_workers = num_workers,
        pin_memory = torch.cuda.is_available(),
        generator = create_generator(seed + 1),
        worker_init_fn = seed_worker
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size = batch_size,
        shuffle = False,
        num_workers = num_workers,
        pin_memory = torch.cuda.is_available(),
        generator = create_generator(seed + 2),
        worker_init_fn = seed_worker
    )

    return train_loader, val_loader, test_loader