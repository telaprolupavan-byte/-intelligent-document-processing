
import torch.nn as nn
from torchvision import models


def build_model(
    num_classes=3,
    pretrained=True,
    freeze_backbone=True,
    fine_tune=False
):
    """
    Build ResNet18 for document classification.

    fine_tune=True:
        Unfreeze layer4 and classification head.
    """

    if pretrained:
        weights = models.ResNet18_Weights.DEFAULT
    else:
        weights = None

    model = models.resnet18(weights=weights)

    # Initially freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Replace the original classification head
    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, num_classes)

    # New classification head must be trainable
    for param in model.fc.parameters():
        param.requires_grad = True

    # Fine-tuning experiment
    if fine_tune:
        for param in model.layer4.parameters():
            param.requires_grad = True

    # Feature extraction experiment
    elif not freeze_backbone:
        for param in model.parameters():
            param.requires_grad = True

    return model
