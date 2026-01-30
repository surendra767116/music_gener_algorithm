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

        features = np.hstack((
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.mean(spectral, axis=1),
            np.mean(zcr),
            np.mean(centroid),
            np.std(centroid),
            np.mean(rolloff),
            np.mean(bandwidth),
            np.mean(rms),
            np.std(rms),
            np.array([tempo])
        ))

        return features

    except Exception as e:
        print("Error reading:", file_path)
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
# 2. Load Dataset
# -------------------------------
DATASET_PATH = "dataset"
features = []
labels = []

print("Loading dataset...")

for genre in os.listdir(DATASET_PATH):
    genre_path = os.path.join(DATASET_PATH, genre)
    if os.path.isdir(genre_path):
        for file in os.listdir(genre_path):
            if file.lower().endswith(".wav"):
                file_path = os.path.join(genre_path, file)
                feat = extract_features(file_path)
                if feat is not None:
                    features.append(feat)
                    labels.append(genre)

print("Dataset loading completed.")

# -------------------------------
# 3. Dataset Check
# -------------------------------
print("\nSamples per genre:")
label_counts = Counter(labels)
print(label_counts)

if len(features) < 10:
    raise SystemExit("❌ Not enough audio files. Add more songs.")

if len(set(labels)) < 2:
    raise SystemExit("❌ Need at least two genres.")

# Check if any genre has too few samples for stratified split
min_samples_per_genre = min(label_counts.values())
if min_samples_per_genre < 2:
    raise SystemExit(f"❌ Each genre needs at least 2 samples. Minimum found: {min_samples_per_genre}")

# -------------------------------
# -------------------------------
# 4. Encode Dataset
# -------------------------------
X = np.array(features)
y = np.array(labels)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# -------------------------------
# 5. Train-Test Split (STRATIFIED)
# -------------------------------
# Use smaller test_size if dataset is small to ensure each genre has test samples
test_size = 0.25 if len(features) > 40 else 0.2
if min_samples_per_genre < 4:
    test_size = 0.15  # Even smaller if genres have few samples

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=test_size,
    random_state=42,
    stratify=y_encoded
)

print(f"\nTrain set size: {len(X_train)}, Test set size: {len(X_test)}")
print("Train set samples per genre:")
train_label_counts = Counter(encoder.inverse_transform(y_train))
print(train_label_counts)
print("Test set samples per genre:")
test_label_counts = Counter(encoder.inverse_transform(y_test))
print(test_label_counts)
missing_test_genres = set(encoder.classes_) - set(test_label_counts)
if missing_test_genres:
    print("⚠️  No test samples for:", ", ".join(sorted(missing_test_genres)))

# -------------------------------
# 6. Model Configuration
# -------------------------------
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

run_cross_validation(X, y_encoded, base_estimator, encoder)

# -------------------------------
# 7. Train Model (Improved SVM)
# -------------------------------
print("\nTraining model...")
model = clone(base_estimator)
model.fit(X_train, y_train)

# -------------------------------
# 8. Evaluation
# -------------------------------
y_pred = model.predict(X_test)

print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_,
        zero_division=0
    )
)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix (rows=true, cols=pred):")
print(cm)
print("Labels order:", list(encoder.classes_))

# -------------------------------
# 9. Predict New Song
# -------------------------------
def predict_genre(song_path):
    feat = extract_features(song_path)
    if feat is None:
        raise ValueError(f"Could not extract features from {song_path}")

    feat = feat.reshape(1, -1)
    pred = model.predict(feat)

    try:
        probabilities = model.predict_proba(feat)[0]
        ranked_indices = np.argsort(probabilities)[::-1]
        class_names = encoder.classes_
        print("\nTop genre probabilities:")
        for idx in ranked_indices[:3]:
            print(f"  {class_names[idx]}: {probabilities[idx]:.2%}")
    except Exception:
        probabilities = None

    return encoder.inverse_transform(pred)[0]


# -------------------------------
# 10. Example Prediction
# -------------------------------
TEST_SONG = "test_song.wav"

if os.path.exists(TEST_SONG):
    print("\nPredicted Genre:", predict_genre(TEST_SONG))
else:
    print("\nAdd 'test_song.wav' to predict genre.")
