import io
import os
import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from PIL import Image
from torchvision import models, transforms

app = Flask(__name__)

MODEL_PATH = "cats_vs_dogs_model.pt"
IMG_SIZE = 160
device = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

print("Loading model...")
checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
class_names = checkpoint["classes"]

model = models.mobilenet_v2(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(model.last_channel, 1),
    nn.Sigmoid(),
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()
print(f"Model loaded. Classes: {class_names}")


def prepare_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = transform(image)
    return tensor.unsqueeze(0).to(device)


@app.route("/")
def root():
    return jsonify({"status": "ok", "message": "Cats vs Dogs API running. POST an image to /predict."})


@app.route("/health")
def health():
    return jsonify({"status": "healthy"})


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided. Send with field name 'image'."}), 400
    try:
        image_bytes = request.files["image"].read()
        input_tensor = prepare_image(image_bytes)
        with torch.no_grad():
            output = model(input_tensor).item()
        predicted_index = 1 if output > 0.5 else 0
        predicted_class = class_names[predicted_index]
        confidence = output if output > 0.5 else 1 - output
        return jsonify({"prediction": predicted_class, "confidence": round(confidence, 4)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)