
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("iris_model.pkl")
class_names = joblib.load("class_names.pkl")

@app.route("/")
def home():
    return "Machine Learning Model is Running!"

@app.route("/health")
def health():
    return jsonify({"status": "healthy"})

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not isinstance(data, dict) or "features" not in data:
        return jsonify({"error": "Please provide features"}), 400

    try:
        features = np.array(data["features"], dtype=float)

        if features.shape != (4,) or not np.isfinite(features).all():
            return jsonify({"error": "Provide exactly 4 valid numeric features"}), 400

        prediction = model.predict([features])[0]

        return jsonify({
            "prediction": int(prediction),
            "flower_name": str(class_names[prediction])
        })

    except (TypeError, ValueError):
        return jsonify({"error": "Invalid feature values"}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
