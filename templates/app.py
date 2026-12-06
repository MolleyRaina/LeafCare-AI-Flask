from flask import Flask, render_template, request, jsonify
from PIL import Image, ImageOps
import numpy as np
import tensorflow as tf
import json, os, io

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
Image.MAX_IMAGE_PIXELS = 50_000_000

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "leaf_disease_model.keras")
CLASSES_PATH = os.path.join(BASE_DIR, "class_names.json")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

# ---- Tunable thresholds ----
MIN_GREEN_RATIO = 0.30   # set to 0.0 to disable once you have a not_leaf class
MIN_CONFIDENCE = 80.0    # top prediction must be at least this (%)
MIN_MARGIN = 20.0        # top1 must beat top2 by at least this (points)
REJECT_KEYWORDS = ("not_leaf", "not leaf", "background", "other")

model = None
class_names = []


def load_assets():
    global model, class_names
    if not (os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH)):
        return False
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    if model.output_shape[-1] != len(class_names):
        raise ValueError("class_names.json does not match model output size")
    return True


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def green_ratio(image):
    """Fraction of clearly green pixels (hue ~45-160 degrees)."""
    hsv = np.asarray(image.convert("HSV"), dtype=np.uint8)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # PIL hue is 0-255 (= 0-360 deg). 32..113 is roughly 45..160 degrees.
    mask = (h >= 32) & (h <= 113) & (s >= 60) & (v >= 50)
    return float(mask.mean())


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "Image is too large (max 10 MB)."}), 413


@app.route("/")
def home():
    return render_template("index.html", model_ready=(model is not None))


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model files are missing. Add leaf_disease_model.keras and class_names.json to the project folder, then restart the server."}), 503
    if "leaf_image" not in request.files:
        return jsonify({"error": "Please choose a leaf image first."}), 400
    file = request.files["leaf_image"]
    if not file or file.filename == "":
        return jsonify({"error": "Please choose a leaf image first."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Please upload a JPG, JPEG, PNG or WEBP image."}), 400

    # Decode image
    try:
        image = Image.open(io.BytesIO(file.read()))
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize((160, 160))
    except Exception:
        app.logger.exception("Image decode failed")
        return jsonify({"error": "Could not read this image."}), 400

    # Layer 1: enough leaf-like color?
    gr = green_ratio(image)
    app.logger.info("green_ratio=%.2f", gr)
    if gr < MIN_GREEN_RATIO:
        return jsonify({"error": "This doesn't look like a plant leaf. Please upload a clear photo of a single leaf."}), 422

    # Predict
    try:
        arr = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
        probabilities = model(arr, training=False).numpy()[0]
        top_indices = np.argsort(probabilities)[-3:][::-1]
        top3 = [
            {"name": class_names[int(i)], "confidence": round(float(probabilities[i]) * 100, 2)}
            for i in top_indices
        ]
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Could not process this image."}), 400

    best = top3[0]
    margin = best["confidence"] - top3[1]["confidence"] if len(top3) > 1 else 100.0
    app.logger.info("best=%s conf=%.2f margin=%.2f", best["name"], best["confidence"], margin)

    # Layer 2: model says it's not a leaf (needs a not_leaf class)
    if any(k in best["name"].lower() for k in REJECT_KEYWORDS):
        return jsonify({"error": "This doesn't look like a plant leaf. Please upload a clear photo of a single leaf."}), 422

    # Layer 3: model is unsure
    if best["confidence"] < MIN_CONFIDENCE or margin < MIN_MARGIN:
        return jsonify({"error": "The result is uncertain. Please upload a clearer, closer photo of a single leaf on a plain background."}), 422

    healthy = "healthy" in best["name"].lower()
    return jsonify({
        "prediction": best["name"],
        "confidence": best["confidence"],
        "status": "Healthy leaf" if healthy else "Possible disease detected",
        "healthy": healthy,
        "top3": top3,
    })


# Load at import time so waitress/gunicorn work too
ready = load_assets()
print("LeafCare AI model loaded." if ready else "Model files not found yet. Follow README setup steps.")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)