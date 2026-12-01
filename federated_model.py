import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image
from pathlib import Path

# ---------------------------------
# 1. Device configuration
# ---------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------
# 2. Model file location
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "federated_resnet18_global.pth"

# ---------------------------------
# 3. Emotion classes
# ---------------------------------

class_names = [
    "Anger",
    "Fear",
    "Joy",
    "Sadness",
    "Surprise",
    "Natural"
]

# ---------------------------------
# 4. Image preprocessing
# ---------------------------------

transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------------------------
# 5. Create ResNet18 model
# ---------------------------------

model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 6)

# ---------------------------------
# 6. Load federated checkpoint
# ---------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

print("Federated model loaded successfully!")
print("Device:", device)

# ---------------------------------
# 7. Emotion prediction function
# ---------------------------------

def predict_emotion(image):

    if isinstance(image, (str, Path)):
        image = Image.open(image)

    image = image.convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probabilities, dim=1)

    return {
        "emotion": class_names[predicted.item()],
        "confidence": round(confidence.item() * 100, 2)
    }