import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from idp.classifier.dataset import get_transforms
from idp.classifier.model import build_model


DEVICE = torch.device("cpu")
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT_PATH = (
    PROJECT_ROOT / "artifacts" / "best_document_classifier_finetuned.pth"
)
CHECKPOINT_PATH = Path(
    os.getenv("IDP_CLASSIFIER_CHECKPOINT", str(DEFAULT_CHECKPOINT_PATH))
).expanduser()


def load_model():
    """Load the trained classifier checkpoint and return an eval-mode model."""
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            "Classifier checkpoint not found at "
            f"'{CHECKPOINT_PATH}'. Set IDP_CLASSIFIER_CHECKPOINT to the "
            "checkpoint location or train the classifier first."
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    class_names = checkpoint["class_names"]
    model = build_model(
        num_classes=len(class_names),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, class_names


def predict_pil_image(image: Image.Image, model: torch.nn.Module, class_names: list[str]) -> dict[str, Any]:
    """Classify a PIL image and return the predicted class and softmax scores."""
    image = image.convert("RGB")
    image_tensor = get_transforms()(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = F.softmax(logits, dim=1)
        confidence, predicted_index = torch.max(probabilities, dim=1)

    predicted_class = class_names[predicted_index.item()]
    return {
        "predicted_document_class": predicted_class,
        "confidence": round(confidence.item(), 4),
        "probabilities": {
            class_names[index]: round(probabilities[0][index].item(), 4)
            for index in range(len(class_names))
        },
    }


def predict_image(image_path: str | Path) -> dict[str, Any]:
    """Convenience wrapper for classifying an image from disk."""
    model, class_names = load_model()
    with Image.open(image_path) as image:
        return predict_pil_image(image, model, class_names)


if __name__ == "__main__":
    sample_directory = PROJECT_ROOT / "data" / "documents" / "test" / "invoice"
    sample_images = sorted(sample_directory.glob("*.png"))

    if not sample_images:
        raise SystemExit(
            f"No PNG samples found in '{sample_directory}'. "
            "Check that the document dataset is available."
        )

    prediction = predict_image(sample_images[0])
    print("Prediction:", prediction)
