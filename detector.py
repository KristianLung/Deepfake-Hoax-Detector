# detector.py
# Loads the trained deepfake model and exposes a predict() function
# Imported by app.py and scripts
# Bunch of imported things that I lowkey barely have any idea what they do but they work so I salute

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# FILE PATH HANDLING 
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

# MODEL CONFIG 
MODEL_PATH = "models/deepfake_xception.h5"
IMG_SIZE = 224

# LOAD MODEL
_model = None

def _get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run train.py first."
            )
        print(f"Loading model from {MODEL_PATH}...")
        _model = load_model(MODEL_PATH)
        print("Model loaded.")
    return _model


# PUBLIC FUNCTION
def predict(img_path):
    """
    Predict whether an image is REAL or FAKE.

    Args:
        img_path: path to an image file

    Returns:
        dict with keys: label, confidence, raw_score
    """
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    model = _get_model()

    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = image.img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    score = float(model.predict(arr, verbose=0)[0][0])

    # class_indices from training: {'deepfake': 0, 'real': 1}
    label = "REAL" if score > 0.5 else "DEEPFAKE"
    confidence = score if score > 0.5 else 1 - score

    return {
        "label": label,
        "confidence": confidence,
        "raw_score": score,
    }


# CLI ENTRY (optional)
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python detector.py <path_to_image>")
        sys.exit(1)

    result = predict(sys.argv[1])
    print(f"Prediction: {result['label']}")
    print(f"Confidence: {result['confidence'] * 100:.2f}%")
    print(f"Raw score:  {result['raw_score']:.4f}")