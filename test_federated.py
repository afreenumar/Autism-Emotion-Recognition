from pathlib import Path
from federated_model import predict_emotion

# Find the project folder
BASE_DIR = Path(__file__).resolve().parent

# Put your test image inside the data folder
image_path = BASE_DIR / "data" / "test_image.jpg"

# Check whether image exists
if not image_path.exists():
    print("ERROR: Test image not found!")
    print("Place an image named test_image.jpg inside the data folder.")
else:
    result = predict_emotion(image_path)

    print("\nPrediction Result")
    print("-----------------")
    print("Emotion:", result["emotion"])
    print("Confidence:", result["confidence"], "%")