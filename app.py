from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import json
import os
from utils import preprocess_image

app = Flask(__name__)

# ---------------- BASE PATH ----------------
BASE_DIR = os.path.dirname(__file__)  # Ensures relative paths work on Render

# ---------------- LOAD MODEL ----------------
MODEL_PATH = os.path.join(BASE_DIR, "final_model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None  # API will return error if model is missing

try:
    with open(CLASS_PATH, "r") as f:
        class_names = json.load(f)
except Exception as e:
    print(f"Error loading class names: {e}")
    class_names = []

# ---------------- HEALTH CHECK ----------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "running",
        "message": "Plant Disease API is live 🌱"
    })

# ---------------- PREDICTION ROUTE ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if model is None or not class_names:
        return jsonify({"error": "Model or class names not loaded"}), 500

    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        image_file = request.files["image"]

        # preprocess image
        img_array = preprocess_image(image_file)

        # predict
        preds = model.predict(img_array)
        index = int(np.argmax(preds))
        confidence = float(np.max(preds))

        result = {
            "class_name": class_names[index],
            "confidence": round(confidence * 100, 2)
        }

        return jsonify(result)

    except Exception as e:
        # log the error in Render logs
        print("Error in /predict:", str(e))
        return jsonify({"error": str(e)}), 500

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    # Render sets the PORT environment variable automatically
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
