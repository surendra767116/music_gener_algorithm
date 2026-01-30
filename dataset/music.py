# ==========================================
# Improved Music Genre Classification (Single File)
# ==========================================

import os
from collections import Counter

import librosa
import numpy as np

from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

# -------------------------------
# 1. Feature Extraction
# -------------------------------
def extract_features(file_path):
    try:
        # Load fixed length audio (30 sec, mono)
        audio, sr = librosa.load(file_path, sr=22050, mono=True, duration=30)

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        spectral = librosa.feature.spectral_contrast(y=audio, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(audio)
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        rms = librosa.feature.rms(y=audio)
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)

        feature_blocks = [
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.mean(spectral, axis=1),
            np.array([np.mean(zcr)]),
            np.array([np.mean(centroid)]),
            np.array([np.std(centroid)]),
            np.array([np.mean(rolloff)]),
            np.array([np.mean(bandwidth)]),
            np.array([np.mean(rms)]),
            np.array([np.std(rms)]),
            np.array([tempo])
        ]

        feature_blocks = [np.ravel(block) for block in feature_blocks]
        features = np.concatenate(feature_blocks)

        return features

    except Exception as e:
        print("Error reading:", file_path, "-", e)
        return None


def run_cross_validation(X_data, y_data, estimator, encoder, max_folds=5):
    class_counts = np.bincount(y_data)
    if len(class_counts) == 0:
        print("No data available for cross-validation.")
        return

    max_possible = class_counts.min()
    if max_possible < 2:
        print("\nSkipping cross-validation: need at least 2 samples per genre.")
        return

    splits = min(max_folds, max_possible)
    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
    scores = []

    print(f"\nRunning {splits}-fold stratified cross-validation...")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        estimator_fold = clone(estimator)
        estimator_fold.fit(X_data[train_idx], y_data[train_idx])
        preds = estimator_fold.predict(X_data[test_idx])
        fold_accuracy = accuracy_score(y_data[test_idx], preds)
        scores.append(fold_accuracy)
        print(f"  Fold {fold}: {fold_accuracy:.4f}")

    print(f"CV accuracy mean: {np.mean(scores):.4f} ± {np.std(scores):.4f}")


# -------------------------------
def detect_dataset_path(dataset_path=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if dataset_path:
        resolved = os.path.abspath(dataset_path)
    else:
        candidate = os.path.join(script_dir, "dataset")
        resolved = candidate if os.path.isdir(candidate) else script_dir
    if not os.path.isdir(resolved):
        raise ValueError(f"Dataset path does not exist: {resolved}")
    return resolved


def train_classifier(dataset_path=None, run_cv=True, verbose=True):
    dataset_path = detect_dataset_path(dataset_path)
    if verbose:
        print(f"Loading dataset from: {dataset_path}")

    features = []
    labels = []

    for genre in os.listdir(dataset_path):
        genre_path = os.path.join(dataset_path, genre)
        if os.path.isdir(genre_path):
            for file in os.listdir(genre_path):
                if file.lower().endswith(".wav"):
                    file_path = os.path.join(genre_path, file)
                    feat = extract_features(file_path)
                    if feat is not None:
                        features.append(feat)
                        labels.append(genre)

    if verbose:
        print("Dataset loading completed.")

    label_counts = Counter(labels)
    if verbose:
        print("\nSamples per genre:")
        print(label_counts)

    if len(features) < 10:
        raise ValueError("Not enough audio files. Add more songs.")

    if len(set(labels)) < 2:
        raise ValueError("Need at least two genres.")

    min_samples_per_genre = min(label_counts.values())
    if min_samples_per_genre < 2:
        raise ValueError(
            f"Each genre needs at least 2 samples. Minimum found: {min_samples_per_genre}"
        )

    X = np.array(features)
    y = np.array(labels)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    test_size = 0.25 if len(features) > 40 else 0.2
    if min_samples_per_genre < 4:
        test_size = 0.15

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=42,
        stratify=y_encoded
    )

    if verbose:
        print(f"\nTrain set size: {len(X_train)}, Test set size: {len(X_test)}")
        print("Train set samples per genre:")
        train_label_counts = Counter(encoder.inverse_transform(y_train))
        print(train_label_counts)
        print("Test set samples per genre:")
        test_label_counts = Counter(encoder.inverse_transform(y_test))
        print(test_label_counts)
        missing_test_genres = set(encoder.classes_) - set(test_label_counts)
        if missing_test_genres:
            print("Warning: No test samples for", ", ".join(sorted(missing_test_genres)))
    else:
        train_label_counts = Counter(encoder.inverse_transform(y_train))
        test_label_counts = Counter(encoder.inverse_transform(y_test))

    base_estimator = Pipeline([
        ("scaler", StandardScaler()),
        (
            "svc",
            SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                probability=True,
                class_weight="balanced"
            )
        ),
    ])

    if run_cv:
        run_cross_validation(X, y_encoded, base_estimator, encoder)

    if verbose:
        print("\nTraining model...")
    model = clone(base_estimator)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_,
        zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    if verbose:
        print("\nModel Accuracy:", accuracy)
        print("\nClassification Report:\n")
        print(report)
        print("Confusion Matrix (rows=true, cols=pred):")
        print(cm)
        print("Labels order:", list(encoder.classes_))

    return {
        "model": model,
        "encoder": encoder,
        "dataset_path": dataset_path,
        "label_counts": label_counts,
        "train_distribution": train_label_counts,
        "test_distribution": test_label_counts,
        "classification_report": report,
        "confusion_matrix": cm,
        "accuracy": accuracy,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
    }


def predict_genre(song_path, model, encoder, top_k=3):
    feat = extract_features(song_path)
    if feat is None:
        raise ValueError(f"Could not extract features from {song_path}")

    feat = feat.reshape(1, -1)
    pred = model.predict(feat)

    top_probabilities = []
    try:
        probabilities = model.predict_proba(feat)[0]
        ranked_indices = np.argsort(probabilities)[::-1]
        class_names = encoder.classes_
        for idx in ranked_indices[:top_k]:
            top_probabilities.append(
                {
                    "genre": class_names[idx],
                    "probability": float(probabilities[idx])
                }
            )
    except Exception:
        probabilities = None

    label = encoder.inverse_transform(pred)[0]
    return label, top_probabilities


def main():
    try:
        artifacts = train_classifier()
    except ValueError as exc:
        print(exc)
        raise SystemExit(1)

    model = artifacts["model"]
    encoder = artifacts["encoder"]

    test_song = "test_song.wav"
    if os.path.exists(test_song):
        label, top_probs = predict_genre(test_song, model, encoder)
        if top_probs:
            print("\nTop genre probabilities:")
            for entry in top_probs:
                print(f"  {entry['genre']}: {entry['probability']:.2%}")
        print("\nPredicted Genre:", label)
    else:
        print("\nAdd 'test_song.wav' to predict genre.")


if __name__ == "__main__":
    main()
