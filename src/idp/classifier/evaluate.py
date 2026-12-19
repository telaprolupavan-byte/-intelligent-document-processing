
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from idp.classifier.model import build_model
from idp.classifier.dataset import get_dataloaders


DEVICE = torch.device("cpu")
CHECKPOINT_PATH = "artifacts/best_document_classifier_finetuned.pth"


def main():
    _, _, test_loader, class_names = get_dataloaders(
        batch_size=16
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = build_model(
        num_classes=len(class_names),
        pretrained=False,
        freeze_backbone=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.tolist())

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    print("\nTest Accuracy:", round(accuracy, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            all_labels,
            all_predictions,
            labels=list(range(len(class_names)))
        )
    )


if __name__ == "__main__":
    main()

