# Smart Waste Classification & Management System

## Features
- Streamlit image-upload interface.
- CNN-based transfer-learning pipeline using MobileNetV2.
- Three target classes: Organic, Recyclable, Non-Recyclable.
- Image preprocessing, prediction confidence, and suggested bin guidance.

## Important model setup
The source code is included, but a trained model is not bundled. Training requires a properly labelled image dataset.

Arrange your dataset like this:
```text
dataset/
  train/
    Organic/
    Recyclable/
    Non-Recyclable/
  validation/
    Organic/
    Recyclable/
    Non-Recyclable/
```
Put images into the matching folders. Keep class names exactly as shown.

## Install and train
```bash
pip install -r requirements.txt
python train.py
```
Training downloads MobileNetV2 ImageNet weights when internet is available and saves:
`models/waste_classifier.keras`

## Run the app
```bash
streamlit run app.py
```

## Notes
- Use a balanced dataset with varied lighting, backgrounds, and object angles.
- Keep a separate test set for final evaluation.
- Do not treat model output as authoritative waste-disposal guidance; local rules vary.
