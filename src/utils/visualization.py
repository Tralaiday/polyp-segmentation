from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


def select_prediction_output(
    outputs: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    output_index: int = -1,
) -> torch.Tensor:
    """Select a segmentation logits tensor from single- or multi-output models."""
    if isinstance(outputs, torch.Tensor):
        return outputs
    if isinstance(outputs, (list, tuple)):
        if not outputs:
            raise ValueError("Model outputs cannot be empty.")
        selected = outputs[output_index]
        if not isinstance(selected, torch.Tensor):
            raise TypeError("Selected model output must be a torch.Tensor.")
        return selected
    raise TypeError("Model outputs must be a tensor, list, or tuple.")


def prediction_probabilities(
    outputs: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    output_index: int = -1,
) -> torch.Tensor:
    """Convert a model's selected segmentation logits to probabilities."""
    return torch.sigmoid(select_prediction_output(outputs, output_index))


def plot_history(
    history: pd.DataFrame | Iterable[dict],
    save_path: str | Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot training losses and validation metrics from trainer history."""
    frame = history if isinstance(history, pd.DataFrame) else pd.DataFrame(history)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(frame["epoch"], frame["train_loss"], label="Train Loss")
    axes[0].plot(frame["epoch"], frame["val_loss"], label="Validation Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    axes[1].plot(frame["epoch"], frame["val_dice"], label="Validation Dice")
    axes[1].plot(frame["epoch"], frame["val_iou"], label="Validation IoU")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")

    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig, axes


def plot_predictions(
    images: torch.Tensor,
    masks: torch.Tensor,
    predictions: torch.Tensor,
    max_samples: int = 4,
    threshold: float = 0.5,
    mean: tuple[float, ...] = DEFAULT_MEAN,
    std: tuple[float, ...] = DEFAULT_STD,
    save_path: str | Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot images, masks, probability maps, and thresholded overlays."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must have shape [B, 3, H, W].")
    if masks.ndim != 4 or masks.shape[1] != 1:
        raise ValueError("masks must have shape [B, 1, H, W].")
    if predictions.ndim != 4 or predictions.shape[1] != 1:
        raise ValueError("predictions must have shape [B, 1, H, W].")
    if images.shape[0] != masks.shape[0] or images.shape[0] != predictions.shape[0]:
        raise ValueError("images, masks, and predictions must have the same batch size.")
    if predictions.shape != masks.shape:
        raise ValueError("predictions and masks must have the same shape.")
    if max_samples < 1:
        raise ValueError("max_samples must be at least 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    if not torch.isfinite(predictions).all():
        raise ValueError("predictions must contain only finite values.")
    if torch.any((predictions < 0) | (predictions > 1)):
        raise ValueError("predictions must contain probabilities in [0, 1].")

    images = images.detach().cpu()
    masks = masks.detach().cpu()
    predictions = predictions.detach().cpu()
    num_samples = min(max_samples, images.size(0))

    mean_tensor = torch.tensor(mean).view(3, 1, 1)
    std_tensor = torch.tensor(std).view(3, 1, 1)
    fig, axes = plt.subplots(
        num_samples,
        4,
        figsize=(14, 3.5 * num_samples),
        squeeze=False,
    )

    for index in range(num_samples):
        image = (images[index] * std_tensor + mean_tensor).clamp(0, 1)
        image = image.permute(1, 2, 0).numpy()
        ground_truth = masks[index, 0].numpy()
        prediction = predictions[index, 0].numpy()

        overlay = image.copy()
        selected = prediction > threshold
        overlay[selected] = (
            0.6 * overlay[selected] + 0.4 * np.array([1.0, 0.0, 0.0])
        )

        axes[index, 0].imshow(image)
        axes[index, 1].imshow(ground_truth, cmap="gray", vmin=0, vmax=1)
        axes[index, 2].imshow(prediction, cmap="gray", vmin=0, vmax=1)
        axes[index, 3].imshow(overlay)
        for axis in axes[index]:
            axis.axis("off")

    for axis, title in zip(
        axes[0],
        ["Original Image", "Ground Truth", "Prediction", "Overlay"],
    ):
        axis.set_title(title)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig, axes


def _save_figure(fig: plt.Figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
