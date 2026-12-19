
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from idp.classifier.model import build_model
from idp.classifier.dataset import get_dataloaders


EPOCHS = 5
DEVICE = torch.device("cpu")

ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = (
    ARTIFACT_DIR / "best_document_classifier_finetuned.pth"
)


def run_epoch(model, loader, criterion, optimizer=None):
    is_training = optimizer is not None

    # Set the entire model to evaluation mode first.
    # This keeps BatchNorm running statistics fixed.
    model.eval()

    if is_training:
        # Enable training behavior only for trainable layers.
        model.layer4.train()
        model.fc.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def main():
    train_loader, val_loader, _, class_names = get_dataloaders(
        batch_size=16
    )

    print("Classes:", class_names)
    print("Device:", DEVICE)

    model = build_model(
        num_classes=len(class_names),
        pretrained=True,
        fine_tune=True
    )

    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam([
        {
            "params": model.layer4.parameters(),
            "lr": 0.00001
        },
        {
            "params": model.fc.parameters(),
            "lr": 0.0001
        }
    ])

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Accuracy: {train_accuracy:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "class_to_idx": train_loader.dataset.class_to_idx,
                    "best_val_loss": best_val_loss,
                },
                CHECKPOINT_PATH
            )

            print("Saved best fine-tuned model:", CHECKPOINT_PATH)

    print("\nFine-tuning complete.")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":
    main()



