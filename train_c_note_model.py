"""
Beginner C-note classifier using scikit-learn.
Run from your Music_AI_Project folder:
    python -m pip install scikit-learn pillow pandas numpy matplotlib joblib
    python train_c_note_model.py

Expected:
Music_AI_Project/
  train_c_note_model.py
  music_c_dataset/
    labels.csv
    images/C/...
    images/not_C/...
"""
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "music_c_dataset"
CSV = DATA / "labels.csv"
W, H = 64, 64

def image_to_numbers(path):
    with Image.open(path) as im:
        im = im.convert("L").resize((W, H))
        return np.asarray(im, dtype=np.float32).flatten() / 255.0

def main():
    if not CSV.exists():
        raise FileNotFoundError(f"Cannot find {CSV}. Check your folder layout.")

    labels = pd.read_csv(CSV)
    features, targets = [], []
    print(f"Loading images listed in {len(labels)} CSV rows...")

    for _, row in labels.iterrows():
        image_path = ROOT / str(row["relative_image_path"])
        if not image_path.exists():
            image_path = DATA / "images" / str(row["class_name"]) / str(row["image_id"])
        if not image_path.exists():
            print("Missing image:", image_path)
            continue
        try:
            features.append(image_to_numbers(image_path))
            targets.append(str(row["class_name"]))
        except Exception as error:
            print(f"Could not read {image_path}: {error}")

    if len(features) < 10:
        raise RuntimeError("Too few images loaded. Check that the PNG image folders are present.")

    X = np.asarray(features)
    y = np.asarray(targets)
    print("Loaded:", len(X), "images")
    print("Class counts:", pd.Series(y).value_counts().to_dict())

    # Hold back 20% for testing; stratify keeps the class proportions similar.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Random Forest learns patterns from the pixel values.
    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    print("Training model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("\\nTEST ACCURACY:", f"{accuracy_score(y_test, predictions):.1%}")
    print("\\nCLASSIFICATION REPORT")
    print(classification_report(y_test, predictions, zero_division=0))

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=["C", "not_C"], cmap="Blues", values_format="d"
    )
    plt.title("C-Note Recognition: Confusion Matrix")
    plt.tight_layout()
    chart = ROOT / "scikit_learn_confusion_matrix.png"
    plt.savefig(chart, dpi=160)
    plt.show()
    plt.close()

    model_path = ROOT / "c_note_random_forest.joblib"
    joblib.dump(model, model_path)
    print("\\nSaved model:", model_path)
    print("Saved chart:", chart)
    print("Note: this is a beginner baseline, not a CNN. Test on genuinely new notation images.")

if __name__ == "__main__":
    main()
