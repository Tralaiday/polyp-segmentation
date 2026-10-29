import torch.nn.functional as F

def unet_loss(logits, masks):
    return F.binary_cross_entropy_with_logits(
        logits,
        masks
    )

def structure_loss(logits, masks):
    pass

def pranet_loss(outputs, masks):
    if not isinstance(outputs, (tuple, list)):
        raise TypeError("PraNet outputs must be tuple/list")

    if len(outputs) != 4:
        raise ValueError("Expected 4 PraNet outputs")

    losses = [
        structure_loss(output, masks)
        for output in outputs
    ]

    return sum(losses)