import cv2
import numpy as np

def apply_clahe(image_rgb, clip_limit=2.0):
    """Áp dụng CLAHE trên kênh độ sáng của ảnh RGB."""
    lab = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    result = cv2.merge((l, a, b))

    return cv2.cvtColor(
        result,
        cv2.COLOR_LAB2RGB
    )

def refine_mask(
    binary_mask,
    kernel_size=3,
    opening=False,
    closing=False
):
    """Hậu xử lý mask nhị phân bằng morphology."""
    mask = (binary_mask > 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    if opening:
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

    if closing:
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

    return mask