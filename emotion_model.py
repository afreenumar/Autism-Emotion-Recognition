import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models, transforms
from pathlib import Path


# 1. Emotion classes
EMOTION_CLASSES = [
    "Anger",
    "Fear",
    "Joy",
    "Sadness",
    "Surprise",
    "Natural"
]


# 2. Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# 3. Federated model location
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "federated_resnet18_global.pth"
)


# 4. Create ResNet18
model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(EMOTION_CLASSES)
)


# 5. Load federated checkpoint
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Federated model not found: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()


print("Federated ResNet18 loaded successfully!")
print("Model:", MODEL_PATH.name)
print("Device:", DEVICE)


# 6. Image preprocessing
inference_transform = transforms.Compose([
    transforms.Resize((48, 48)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# 7. Emotion prediction
def predict_emotion(face_image):

    face_image = face_image.convert("L")
    face_image = face_image.convert("RGB")

    image_tensor = inference_transform(face_image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities,
            dim=1
        )

    emotion = EMOTION_CLASSES[
        predicted_index.item()
    ]

    confidence_score = confidence.item() * 100

    return emotion, confidence_score