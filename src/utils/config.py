import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ExperimentConfig:
    """Shared experiment configuration for U-Net, PraNet, and future models."""

    experiment: str = "unet_baseline"
    model_name: str = "unet"
    loss_name: str = "bce"
    optimizer_name: str = "adam"
    backbone_name: str | None = None
    pretrained_backbone: bool = False
    selection_metric: str = "val_dice"
    seed: int = 42
    image_size: int = 352
    batch_size: int = 8
    learning_rate: float = 1e-4
    num_epochs: int = 30
    threshold: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
