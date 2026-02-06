from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import json
from utils import preprocess_image

app = Flask(__name__)

# ---------------- LOAD MODEL ONCE ----------------
model = tf.keras.models.load_model("final_model.keras")

with open("class_names.json", "r") as f:
    class_names = json.load(f)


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
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        image_file = request.files["image"]

        # preprocess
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
        return jsonify({"error": str(e)}), 500


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
