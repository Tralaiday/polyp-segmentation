from src.training.metrics import dice_score, iou_score
from pathlib import Path

import pandas as pd
import torch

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
    prediction_fn = None
):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    best_path = save_dir / "best.pth"
    last_path = save_dir / "last.pth"
    history_path = save_dir / "history.csv"

    history = []
    best_dice = float("-inf")

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, prediction_fn
        )

        val_loss, val_dice, val_iou = validate_one_epoch(
            model, val_loader, criterion, device, prediction_fn
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "val_iou": val_iou
        })

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | "
            f"Val IoU: {val_iou:.4f}"
        )

        best_record = max(
            history,
            key = lambda r: r["val_dice"]
        )

        if val_dice > best_dice:
            best_dice = val_dice

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_dice": val_dice,
                "val_iou": val_iou
            }, best_path)

            print(f"Best checkpoint saved at epoch {epoch}")

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_dice": val_dice,
            "val_iou": val_iou           
        }, last_path)

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

    return history