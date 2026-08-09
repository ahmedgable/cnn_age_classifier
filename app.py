import os
import cv2
import numpy as np

# --- 1. SUPPRESS WARNINGS & LOGS ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
import keras
import gradio as gr
from typing import Dict

# --- FIX KERAS 3 DENSE DESERIALIZATION BUG ---
# نقوم بعمل Patch لدالة from_config الخاصة بـ Dense لحذف quantization_config إذا كان موجوداً
original_dense_from_config = keras.layers.Dense.from_config

@classmethod
def patched_dense_from_config(cls, config):
    config.pop("quantization_config", None)
    return original_dense_from_config(config)

keras.layers.Dense.from_config = patched_dense_from_config

# --- CONFIGURATION & CONSTANTS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.keras")
TARGET_SIZE = (128, 128)
CLASS_NAMES = ["Young", "Middle", "Old"]

# --- MODEL LOADING ---
def load_classification_model() -> tf.keras.Model:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at path: {MODEL_PATH}\n"
            f"Please make sure 'model.keras' is placed inside: {BASE_DIR}"
        )
    try:
        model = keras.models.load_model(
            MODEL_PATH, 
            safe_mode=False,
            compile=False
        )
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load Keras model: {str(e)}")

model = load_classification_model()

# --- PREPROCESSING & INFERENCE ---
def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Preprocess input RGB image for model inference."""
    img = cv2.resize(image, TARGET_SIZE)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)  # Shape: (1, 128, 128, 3)
    return img

def predict_age(image: np.ndarray) -> Dict[str, float]:
    """Inference function wrapped with type hints and edge-case validation."""
    if image is None:
        raise gr.Error("No image provided. Please upload a valid image.")
    
    try:
        processed_img = preprocess_image(image)
        predictions = model.predict(processed_img, verbose=0)[0]
        
        # Softmax formatting for Gradio Output
        return {CLASS_NAMES[i]: float(predictions[i]) for i in range(len(CLASS_NAMES))}
    except Exception as e:
        raise gr.Error(f"Inference Error: {str(e)}")

# --- PROFESSIONAL GRADIO UI (Blocks API) ---
custom_theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="slate"
)

with gr.Blocks(theme=custom_theme, title="Face Age Classifier API") as demo:
    gr.Markdown(
        """
        # 🤖 Face Age Classification System
        Upload a clear facial photo to predict the age group using our deep learning CNN model.
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="numpy", 
                label="Input Image", 
                sources=["upload", "webcam"]
            )
            submit_btn = gr.Button("Analyze Face", variant="primary")
            
        with gr.Column(scale=1):
            label_output = gr.Label(
                num_top_classes=3, 
                label="Confidence Scores"
            )
            
    gr.Examples(
        examples=[],  
        inputs=image_input
    )
    
    submit_btn.click(
        fn=predict_age, 
        inputs=image_input, 
        outputs=label_output,
        api_name="predict"
    )
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, inbrowser=True)