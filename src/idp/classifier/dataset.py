
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Dataset directory
DATA_DIR = Path("data/documents")

# ImageNet normalization values used by pretrained ResNet18
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms():
    """
    Define image preprocessing for ResNet18.
    """

    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])


def get_dataloaders(batch_size=16, num_workers=0):
    """
    Load training, validation and test datasets.

    Returns:
        train_loader
        val_loader
        test_loader
        class_names
    """

    image_transforms = get_transforms()

    # Load images and labels from their class folders
    train_dataset = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=image_transforms
    )

    val_dataset = datasets.ImageFolder(
        DATA_DIR / "val",
        transform=image_transforms
    )

    test_dataset = datasets.ImageFolder(
        DATA_DIR / "test",
        transform=image_transforms
    )

    # Make sure all splits use the same class-to-index mapping
    if not (
        train_dataset.class_to_idx
        == val_dataset.class_to_idx
        == test_dataset.class_to_idx
    ):
        raise ValueError("Class mappings do not match across datasets.")

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    class_names = train_dataset.classes

    return train_loader, val_loader, test_loader, class_names

