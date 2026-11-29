
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models, transforms
from pathlib import Path


# ============================================================
# 1. EMOTION CLASSES
# Must match the exact order used during model training
# ============================================================

EMOTION_CLASSES = [
    "Anger",
    "Fear",
    "Joy",
    "Sadness",
    "Surprise",
    "Natural"
]


# ============================================================
# 2. MODEL CHECKPOINT LOCATION
# ============================================================

MODEL_PATH = (
    Path(__file__).parent
    / "phase13_best_macro_f1.pth"
)


# ============================================================
# 3. SELECT DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 4. RECREATE RESNET18 ARCHITECTURE
# ============================================================

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(EMOTION_CLASSES)
)


# ============================================================
# 5. LOAD TRAINED CHECKPOINT
# ============================================================

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Trained model checkpoint not found: {MODEL_PATH}"
    )


checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)


# Support both raw state dictionaries and saved checkpoints
if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

    elif "model" in checkpoint and isinstance(
        checkpoint["model"], dict
    ):

        state_dict = checkpoint["model"]

    else:

        # Check whether the checkpoint itself is a state dictionary
        if all(
            isinstance(value, torch.Tensor)
            for value in checkpoint.values()
        ):

            state_dict = checkpoint

        else:

            raise ValueError(
                "Could not identify model weights inside checkpoint. "
                f"Available keys: {list(checkpoint.keys())}"
            )

else:

    raise ValueError("Unexpected checkpoint format.")


# Remove DataParallel prefix if present
state_dict = {
    key.replace("module.", "", 1): value
    for key, value in state_dict.items()
}


model.load_state_dict(state_dict)

model = model.to(DEVICE)
model.eval()


print("ResNet18 model loaded successfully!")
print("Checkpoint:", MODEL_PATH.name)
print("Device:", DEVICE)
print("Emotion classes:", EMOTION_CLASSES)


# ============================================================
# 6. IMAGE PREPROCESSING
# Same resize and normalization as validation
# ============================================================

inference_transform = transforms.Compose([

    transforms.Resize((48, 48)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ============================================================
# 7. EMOTION PREDICTION FUNCTION
# ============================================================

def predict_emotion(face_image):

    # Ensure image has 3 RGB channels
    face_image = face_image.convert("RGB")

    # Apply preprocessing
    image_tensor = inference_transform(face_image)

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    # Predict emotion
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
