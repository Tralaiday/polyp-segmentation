import torch

@torch.no_grad()
def dice_score(logits, masks, threshold = 0.5):
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()

    dims = (1, 2, 3)
    eps = 1e-7

    intersection = (preds * masks).sum(dim = dims)
    denominator = preds.sum(dim = dims) + masks.sum(dim = dims)

    dice = (2 * intersection + eps) / (denominator + eps)

    return dice.mean().item()

@torch.no_grad()
def iou_score(logits, masks, threshold = 0.5):
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()

    dims = (1, 2, 3)
    eps = 1e-7

    intersection = (preds * masks).sum(dim = dims)
    union = preds.sum(dim = dims) + masks.sum(dim = dims) - intersection

    iou = (intersection + eps) / (union + eps)

    return iou.mean().item()

# import torch

# def compute_dice_score(logits: torch.Tensor, masks: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
#     """
#     Tính toán Dice Score (F1-Score) từ Logits và Ground Truth Masks.
    
#     Args:
#         logits (torch.Tensor): Output thô từ mô hình (chưa qua sigmoid).
#         masks (torch.Tensor): Mask thực tế (Ground Truth), chứa giá trị 0 hoặc 1.
#         threshold (float): Ngưỡng để phân loại pixel là 1. Mặc định là 0.5.
#         eps (float): Hằng số nhỏ tránh lỗi chia cho 0.
#     """
#     # 1. Chuyển đổi sang xác suất và áp dụng ngưỡng nhị phân
#     probs = torch.sigmoid(logits)
#     preds = (probs > threshold).float()
    
#     # 2. Làm phẳng các tensor để tính toán trên toàn bộ pixel
#     preds = preds.view(-1)
#     targets = masks.float().view(-1)
    
#     # 3. Tính toán các thành phần diện tích
#     intersection = (preds * targets).sum()
#     total_area = preds.sum() + targets.sum()
    
#     # 4. Công thức Dice = (2 * Intersection) / (Diện tích Preds + Diện tích Targets)
#     dice = (2. * intersection + eps) / (total_area + eps)
    
#     return dice.item()


# def compute_iou_score(logits: torch.Tensor, masks: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
#     """
#     Tính toán IoU (Jaccard Index) từ Logits và Ground Truth Masks.
    
#     Args:
#         logits (torch.Tensor): Output thô từ mô hình (chưa qua sigmoid).
#         masks (torch.Tensor): Mask thực tế (Ground Truth), chứa giá trị 0 hoặc 1.
#         threshold (float): Ngưỡng để phân loại pixel là 1. Mặc định là 0.5.
#         eps (float): Hằng số nhỏ tránh lỗi chia cho 0.
#     """
#     # 1. Chuyển đổi sang xác suất và áp dụng ngưỡng nhị phân
#     probs = torch.sigmoid(logits)
#     preds = (probs > threshold).float()
    
#     # 2. Làm phẳng các tensor
#     preds = preds.view(-1)
#     targets = masks.float().view(-1)
    
#     # 3. Tính toán Giao (Intersection) và Hợp (Union)
#     intersection = (preds * targets).sum()
#     union = preds.sum() + targets.sum() - intersection  # Công thức: A + B - (A ∩ B)
    
#     # 4. Công thức IoU = Intersection / Union
#     iou = (intersection + eps) / (union + eps)
    
#     return iou.item()
