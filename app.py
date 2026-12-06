from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import tensorflow as tf
import json, os, io

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "leaf_disease_model.keras")
CLASSES_PATH = os.path.join(BASE_DIR, "class_names.json")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

model = None
class_names = []

def load_assets():
    global model, class_names
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASSES_PATH):
        return False
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    return True

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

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
    try:
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
        image = image.resize((160, 160))
        arr = np.asarray(image, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        probabilities = model.predict(arr, verbose=0)[0]
        top_indices = np.argsort(probabilities)[-3:][::-1]
        top3 = [
            {"name": class_names[int(i)], "confidence": round(float(probabilities[i]) * 100, 2)}
            for i in top_indices
        ]
        best = top3[0]
        healthy = "healthy" in best["name"].lower()
        return jsonify({
            "prediction": best["name"],
            "confidence": best["confidence"],
            "status": "Healthy leaf" if healthy else "Possible disease detected",
            "healthy": healthy,
            "top3": top3
        })
    except Exception as exc:
        return jsonify({"error": f"Could not process this image: {str(exc)}"}), 400

if __name__ == "__main__":
    ready = load_assets()
    print("LeafCare AI model loaded." if ready else "Model files not found yet. Follow README setup steps.")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)