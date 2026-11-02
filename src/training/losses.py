import torch
import torch.nn.functional as F

def unet_loss(logits, masks):
    return F.binary_cross_entropy_with_logits(
        logits,
        masks
    )

def structure_loss(logits, masks):
    if logits.shape != masks.shape:
        raise ValueError("Logits and masks must have the same shape.")
    if logits.ndim != 4:
        raise ValueError("Logits and masks must have shape [B, 1, H, W]")

    masks = masks.float()
    weit = 1 + 5 * torch.abs(
        F.avg_pool2d(masks, kernel_size = 31, stride = 1, padding = 15) - masks
    )
    weighted_bce = F.binary_cross_entropy_with_logits(
        logits, masks, reduction = "none"
    )
    weighted_bce = (
        (weit * weighted_bce).sum(dim = (2, 3))
        / weit.sum(dim = (2, 3)).clamp_min(1e-8)
    )

    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * masks * weit).sum(dim = (2, 3))
    union = ((probabilities + masks) * weit).sum(dim = (2, 3))
    weighted_iou = 1 - (intersection + 1) / (union - intersection + 1)
    return (weighted_bce + weighted_iou).mean()

def pranet_loss(outputs, masks):
    if not isinstance(outputs, (tuple, list)):
        raise TypeError("PraNet outputs must be tuple/list")

    if len(outputs) != 4:
        raise ValueError("Expected 4 PraNet outputs")

    losses = [
        structure_loss(output, masks)
        for output in outputs
    ]

    return torch.stack(losses).sum()