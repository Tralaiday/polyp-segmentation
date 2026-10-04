from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class PolypDataset(Dataset):

    def __init__(
        self,
        image_dir,
        mask_dir,
        split_file,
        transform=None
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform

        with open(split_file, "r", encoding="utf-8") as f:
            self.image_names = [
                line.strip()
                for line in f
                if line.strip()
            ]

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):

        image_name = self.image_names[index]

        image_path = self.image_dir / image_name
        mask_path = self.mask_dir / image_name

        # Đọc ảnh RGB
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Không đọc được image: {image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Đọc mask grayscale
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            raise FileNotFoundError(
                f"Không đọc được mask: {mask_path}"
            )

        # Mask -> {0, 1}
        mask = (mask > 127).astype(np.float32)

        # Image và mask phải transform cùng nhau
        if self.transform is not None:

            transformed = self.transform(
                image=image,
                mask=mask
            )

            image = transformed["image"]
            mask = transformed["mask"]

        # [H, W] -> [1, H, W]
        if isinstance(mask, torch.Tensor):

            if mask.ndim == 2:
                mask = mask.unsqueeze(0)

            mask = mask.float()

        return image, mask