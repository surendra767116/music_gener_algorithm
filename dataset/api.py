"""HTTP API for the Improved Music Genre Classifier."""

import os
import tempfile
from typing import Optional

from flask import Flask, jsonify, request

from music import predict_genre, train_classifier

app = Flask(__name__)

_DATASET_OVERRIDE = os.getenv("GENRESENSE_DATASET")
app.config["MODEL_ARTIFACTS"] = train_classifier(
    dataset_path=_DATASET_OVERRIDE,
    run_cv=False,
    verbose=True
)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    return response


@app.route("/health", methods=["GET"])
def health_check():
    artifacts = app.config["MODEL_ARTIFACTS"]
    return jsonify(
        {
            "status": "ok",
            "dataset_path": artifacts["dataset_path"],
            "labels": sorted(artifacts["label_counts"].keys()),
            "samples": artifacts["label_counts"],
        }
    )


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    if "file" not in request.files:
        return jsonify({"error": "Expected form field named 'file'."}), 400

    file_storage = request.files["file"]
    if file_storage.filename == "":
        return jsonify({"error": "The uploaded file has no name."}), 400

    artifacts = app.config["MODEL_ARTIFACTS"]
    model = artifacts["model"]
    encoder = artifacts["encoder"]

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        temp_path = tmp.name
        file_storage.save(temp_path)

    try:
        label, top_probs = predict_genre(temp_path, model, encoder)
        return jsonify(
            {
                "predicted": label,
                "probabilities": top_probs,
            }
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    app.run(host="0.0.0.0", port=port)
