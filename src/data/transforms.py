import albumentations as A
from albumentations.pytorch import ToTensorV2


IMAGE_SIZE = 352
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_train_transform(image_size = IMAGE_SIZE):
    return A.Compose([
        A.Resize(height = image_size, width = image_size),
        A.HorizontalFlip(p = 0.5),
        A.VerticalFlip(p = 0.5),
        A.Normalize(
            mean=MEAN,
            std=STD
        ),
        ToTensorV2()
    ])


def get_val_transform(image_size = IMAGE_SIZE):
    return A.Compose([
        A.Resize(height = image_size, width = image_size),
        A.Normalize(
            mean=MEAN,
            std=STD
        ),
        ToTensorV2()
    ])