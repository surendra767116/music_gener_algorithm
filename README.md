# Music Genre Classification

Single-file pipeline (`music.py`) that extracts features from WAV files, trains an SVM classifier, and reports accuracy plus per-genre metrics. A helper function is included for predicting the genre of any new song.

## Project Structure

```
.
├── dataset/
│   ├── classical/
│   ├── jazz/
│   ├── pop/
│   └── rock/
├── music.py
└── README.md
```

Each genre folder should contain 16-bit PCM `.wav` clips (ideally ~30 seconds). The script automatically loads every `.wav` file under each genre directory.

## Requirements

- Python 3.8+ (librosa needs modern numpy)
- `librosa`
- `numpy`
- `scikit-learn`

Install everything at once:

```
pip install numpy librosa scikit-learn
```

## Running the Pipeline

```
python music.py
```

The script performs the following steps:

1. Extracts MFCC (mean + std), chroma, spectral contrast, ZCR, centroid, rolloff, bandwidth, RMS, and tempo features via `librosa`.
2. Validates dataset balance (at least two genres, two samples each, minimum total of ten tracks).
3. Encodes labels and performs a stratified train/test split with an adaptive test size; scaling happens inside the model pipeline to avoid leakage.
4. Runs stratified cross-validation with a class-balanced RBF SVM pipeline to provide diagnostic accuracy estimates.
5. Trains the final pipeline, prints accuracy, a full classification report, confusion matrix, and warns if any genre is missing from the test split.
6. Optionally predicts `test_song.wav` (or any other file) and emits top-3 genre probabilities for easier inspection.

## Notes & Tips

- For reliable evaluation, supply at least 4-5 tracks per genre so that every class appears in the test split.
- If you see `0:0` counts or a warning about missing test samples, it means a class never appeared in the test set; add more songs or increase per-class counts.
- Replace or extend the genre folders as needed. Additional genres only require creating a folder and adding `.wav` files.
- Use the cross-validation summary plus confusion matrix to understand where the model still struggles before collecting more data.

## Troubleshooting

- **`librosa` import errors**: ensure you are using a virtual environment with compatible package versions (`python -m venv .venv` → `pip install ...`).
- **`❌ Each genre needs at least 2 samples`**: copy more audio files into that genre folder.
- **Custom predictions**: call `predict_genre("path/to/song.wav")` after training, or drop a file named `test_song.wav` in the root directory before running the script.
