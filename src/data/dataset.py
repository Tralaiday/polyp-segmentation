from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class PolypDataset(Dataset):

    def __init__(self, image_dir, mask_dir, split_file, transform):
        self.transform = transform

        # Đọc danh sách ID từ file split
        with open(split_file, "r", encoding="utf-8") as f:
            self.image_ids = [
                line.strip() for line in f if line.strip()
            ]

        # Ánh xạ ID -> đường dẫn ảnh/mask
        extensions = {".jpg", ".jpeg", ".png"}

        def build_map(directory):
            result = {}
            for p in Path(directory).iterdir():
                if p.is_file() and p.suffix.lower() in extensions:
                    if p.stem in result:
                        raise ValueError(f'Trùng ID: {p.stem}')
                    result[p.stem] = p
            return result

        image_map = build_map(image_dir)
        mask_map = build_map(mask_dir)

        self.samples = []

        for image_id in self.image_ids:
            if image_id not in image_map or image_id not in mask_map:
                raise FileNotFoundError(
                    f"Thiếu ảnh hoặc mask: {image_id}"
                )
            self.samples.append((
                image_map[image_id],
                mask_map[image_id]
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        # Đọc ảnh RGB
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(image_path)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Đọc mask grayscale
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mask_path)

        if image.shape[:2] != mask.shape:
            raise ValueError("Kích thước ảnh và mask không khớp")

        # Binary mask: {0, 1}
        mask = (mask > 127).astype(np.float32)

        # Transform đồng bộ ảnh và mask
        transformed = self.transform(
            image = image,
            mask = mask
        )

        image = transformed["image"]
        mask = transformed["mask"]

        if not isinstance(image, torch.Tensor):
            raise TypeError("Transform phải trả về ảnh Tensor")

        if not isinstance(mask, torch.Tensor):
            raise TypeError("Transform phải trả về mask Tensor")

        # Mask: [H, W] -> [1, H, W]
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        return image.float(), mask.float()