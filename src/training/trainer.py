from src.training.metrics import dice_score, iou_score
import os
import tempfile
from pathlib import Path

import pandas as pd
import torch


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def train_one_epoch(
    model, 
    loader, 
    criterion,
    optimizer,
    device
):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        # Reset gradient
        optimizer.zero_grad()

        # Forward
        logits = model(images)

        # Compute loss
        loss = criterion(logits, masks)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        # Accumulate loss
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    avg_loss = total_loss / total_samples

    return avg_loss

@torch.no_grad()
def validate_one_epoch(
    model,
    loader,
    criterion,
    device,
    prediction_fn = None
):
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_samples = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        loss = criterion(outputs, masks)

        # Select output used for evaluation
        logits = (
            prediction_fn(outputs)
            if prediction_fn is not None
            else outputs
        )

        dice = dice_score(logits, masks)
        iou = iou_score(logits, masks)

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_dice += float(dice) * batch_size
        total_iou += float(iou) * batch_size

        total_samples += batch_size

    val_loss = total_loss / total_samples
    val_dice = total_dice / total_samples
    val_iou = total_iou / total_samples

    return val_loss, val_dice, val_iou

def fit(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    num_epochs,
    save_dir,
    prediction_fn = None,
    resume_from = None,
):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    best_path = save_dir / "best.pth"
    last_path = save_dir / "last.pth"
    history_path = save_dir / "history.csv"

    history = []
    best_dice = float("-inf")
    start_epoch = 1

    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

        checkpoint = torch.load(resume_path, map_location=device)
        required_keys = {"epoch", "model_state_dict", "optimizer_state_dict"}
        missing_keys = required_keys.difference(checkpoint)
        if missing_keys:
            missing = ", ".join(sorted(missing_keys))
            raise KeyError(f"Resume checkpoint is missing keys: {missing}")

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_dice = float(checkpoint.get("best_dice", checkpoint.get("val_dice", -float("inf"))))

        if "history" in checkpoint:
            history = checkpoint["history"]
        elif history_path.exists():
            history = pd.read_csv(history_path).to_dict("records")

        if history:
            best_dice = max(
                best_dice,
                max(float(row["val_dice"]) for row in history),
            )
            if int(history[-1]["epoch"]) != int(checkpoint["epoch"]):
                raise RuntimeError(
                    "Checkpoint epoch and history are inconsistent."
                )

        print(f"Resuming training from epoch {start_epoch}")

    if start_epoch > num_epochs:
        print("Checkpoint already reached the requested number of epochs.")
        return history

    for epoch in range(start_epoch, num_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_dice, val_iou = validate_one_epoch(
            model, val_loader, criterion, device, prediction_fn
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "val_iou": val_iou
        })

        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | "
            f"Val IoU: {val_iou:.4f}"
        )

        if val_dice > best_dice:
            best_dice = val_dice

            _atomic_torch_save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_dice": val_dice,
                "val_iou": val_iou,
                "best_dice": best_dice,
            }, best_path)

            print(f"Best checkpoint saved at epoch {epoch}")

        _atomic_torch_save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_dice": val_dice,
            "val_iou": val_iou,
            "best_dice": best_dice,
            "history": history,
        }, last_path)

        history_temporary_path = history_path.with_suffix(".tmp")
        pd.DataFrame(history).to_csv(history_temporary_path, index=False)
        os.replace(history_temporary_path, history_path)

    return history