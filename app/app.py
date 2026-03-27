import gradio as gr
import numpy as np
import cv2
from tensorflow.keras.models import load_model

IMG_SIZE = 224

# Load model
model = load_model("models/pneumonia_model.h5")

def predict(image):
    img = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    pred = model.predict(img)[0][0]

    if pred > 0.5:
        return f"PNEUMONIA (Confidence: {pred:.2f})"
    else:
        return f"NORMAL (Confidence: {1-pred:.2f})"

# UI
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy"),
    outputs="text",
    title="🧠 Pneumonia Detection AI",
    description="Upload a chest X-ray image to detect pneumonia"
)

interface.launch()
