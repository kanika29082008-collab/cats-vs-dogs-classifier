# Cats vs Dogs Image Classifier

An image classifier that distinguishes cats from dogs, built with **PyTorch** transfer learning and served through a **Flask** REST API.

## What this demonstrates

- Transfer learning with a pretrained CNN (MobileNetV2)
- Building and training an image classification model with PyTorch
- Serving a trained ML model through a REST API with Flask
- Image preprocessing for model inference

## Tech stack

- **PyTorch / torchvision** — model building and training
- **MobileNetV2** — pretrained base model (transfer learning)
- **Flask** — REST API framework
- **Pillow** — image handling for uploaded files

## A note on TensorFlow vs PyTorch

This project was originally planned with TensorFlow, but as of writing, TensorFlow does not yet support Python 3.14. PyTorch already supports 3.14, so this project uses PyTorch instead — the underlying ML concept (transfer learning with a pretrained CNN) is identical regardless of framework.

## How it works

1. `download_dataset.py` downloads the official Microsoft Cats vs Dogs dataset and organizes it into `data/cat/` and `data/dog/` folders.
2. `train.py` builds a model using MobileNetV2 (pretrained on ImageNet) as a frozen feature extractor, adds a small trainable classification head, and trains it.
3. `app.py` loads that model and exposes a `/predict` endpoint: