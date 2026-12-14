from pathlib import Path

from src.data.transforms import get_val_transform
from src.inference.postprocess import refine_mask
from src.models.unet import UNet
from src.models.pranet import PraNet

import cv2
import numpy as np
import torch
import torch.nn.functional as F

def load_model(model_name, checkpoint_path, device):
    """Load mô hình đã huấn luyện từ checkpoint"""
    if model_name == "unet":
        model =UNet(n_channels = 3, n_classes = 1)

    elif model_name == "pranet":
        model = PraNet(
            channel = 32,
            pretrained_backbone = False
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location = "cpu",
        weights_only = True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict = True
    )

    model = model.to(device)
    model.eval()

    return model


def get_final_logits(outputs):
    """Chọn đầu ra cuối cùng của U-Net hoặc PraNet"""
    if isinstance(outputs, (tuple, list)):
        return outputs[-1]
    return outputs

@torch.inference_mode()
def predict_image(
    model,
    image_rgb,
    device,
    image_size=352,
    threshold=0.5,
    opening=False
):
    """Dự đoán probability map và binary mask từ ảnh RGB."""
    height, width = image_rgb.shape[:2]

    transform = get_val_transform(image_size)
    transformed = transform(image=image_rgb)

    image_tensor = (
        transformed["image"]
        .unsqueeze(0)
        .to(device)
    )

    outputs = model(image_tensor)
    logits = get_final_logits(outputs)

    probability_map = (
        torch.sigmoid(logits)[0, 0]
        .cpu()
        .numpy()
    )

    binary_mask = (
        probability_map >= threshold
    ).astype(np.uint8)

    if opening:
        binary_mask = refine_mask(
            binary_mask,
            kernel_size=3,
            opening=True
        )

    # Khôi phục kích thước ảnh ban đầu
    probability_map = cv2.resize(
        probability_map,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    binary_mask = cv2.resize(
        binary_mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    return probability_map, binary_mask