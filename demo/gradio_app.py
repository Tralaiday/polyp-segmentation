import time

import gradio as gr
import numpy as np
import torch

from src.inference.predict import load_model, predict_image


def create_overlay(image, mask, alpha=0.4):
    """Hiển thị vùng phân đoạn bằng màu xanh lá."""
    overlay = image.copy()
    selected = mask > 0

    color = np.array([0, 255, 0])

    overlay[selected] = (
        (1 - alpha) * image[selected]
        + alpha * color
    ).astype(np.uint8)

    return overlay


def create_app(
    checkpoint_path,
    device,
    image_size=352,
    threshold=0.5,
    opening=True
):
    # Chỉ load model một lần khi khởi tạo ứng dụng
    model = load_model(
        model_name="pranet",
        checkpoint_path=checkpoint_path,
        device=device
    )

    def segment(image):
        if image is None:
            raise gr.Error("Vui lòng tải ảnh nội soi lên.")

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        _, mask = predict_image(
            model=model,
            image_rgb=image,
            device=device,
            image_size=image_size,
            threshold=threshold,
            opening=opening
        )

        overlay = create_overlay(image, mask)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = (time.perf_counter() - start) * 1000

        return (
            mask * 255,
            overlay,
            f"{elapsed:.2f} ms"
        )

    app = gr.Interface(
        fn=segment,
        inputs=gr.Image(
            label="Ảnh nội soi",
            type="numpy",
            image_mode="RGB"
        ),
        outputs=[
            gr.Image(
                label="Binary Mask",
                format="png"
            ),
            gr.Image(
                label="Overlay",
                format="png"
            ),
            gr.Textbox(label="Thời gian xử lý")
        ],
        title="Polyp Segmentation with PraNet",
        description=(
            "Phân đoạn vùng polyp trên ảnh nội soi "
            "đại trực tràng bằng PraNet."
        ),
        submit_btn="Phân đoạn",
        clear_btn="Xóa"
    )

    return app