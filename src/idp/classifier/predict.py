
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from idp.classifier.model import build_model
from idp.classifier.dataset import get_transforms


DEVICE = torch.device("cpu")

CHECKPOINT_PATH = Path(
    "artifacts/best_document_classifier_finetuned.pth"
)


def load_model():
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = build_model(
        num_classes=len(class_names),
        pretrained=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, class_names


def predict_pil_image(image, model, class_names):
    image = image.convert("RGB")

    transform = get_transforms()
    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    predicted_class = class_names[predicted_index.item()]

    return {
        "predicted_document_class": predicted_class,
        "confidence": round(confidence.item(), 4),
        "probabilities": {
            class_names[i]: round(probabilities[0][i].item(), 4)
            for i in range(len(class_names))
        }
    }


def predict_image(image_path):
    model, class_names = load_model()

    image = Image.open(image_path)

    return predict_pil_image(image, model, class_names)


if __name__ == "__main__":
    sample_image = Path("data/documents/test/invoice")
    image_path = next(sample_image.glob("*.png"))

    model, class_names = load_model()

    prediction = predict_image(image_path)

    print("Prediction:", prediction)
