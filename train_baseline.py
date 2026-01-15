import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ================ CONFIG ================
FEATURE_PATHS = {
    "audio": Path("features/audio_features.csv"),
    "video": Path("features/video_features.csv"),
    "fusion": Path("features/fusion_features.csv")
}
OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# ========================================


def load_features(path):
    df = pd.read_csv(path)
    df.columns = ["actor", "emotion"] + [f"f{i}" for i in range(df.shape[1] - 2)]
    X = df.drop(["actor", "emotion"], axis=1).astype(float)
    y = df["emotion"]
    groups = df["actor"]  # group by speaker to avoid leakage
    return X, y, groups


def train_and_evaluate(name, X, y, groups):
    print(f"\n🎯 Training {name} model ...")

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Group-aware cross-validation
    gkf = GroupKFold(n_splits=4)
    clf = SVC(kernel="linear", C=1, random_state=42)

    acc_scores = cross_val_score(clf, X_scaled, y_enc, cv=gkf, groups=groups, scoring="accuracy")
    print(f"{name} Accuracy (CV mean): {acc_scores.mean():.3f} ± {acc_scores.std():.3f}")

    # Final fit and confusion matrix
    clf.fit(X_scaled, y_enc)
    preds = clf.predict(X_scaled)
    cm = confusion_matrix(y_enc, preds)

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"confusion_{name}.png")
    plt.close()

    print("Classification Report:")
    print(classification_report(y_enc, preds, target_names=le.classes_))

    return acc_scores.mean()


def main():
    results = {}

    for key, path in FEATURE_PATHS.items():
        if not path.exists():
            print(f"❌ Missing feature file: {path}")
            continue
        X, y, groups = load_features(path)
        acc = train_and_evaluate(key, X, y, groups)
        results[key] = acc

    # Compare models
    plt.figure(figsize=(6, 4))
    plt.bar(results.keys(), results.values(), color=["#7FB3D5", "#82E0AA", "#F7DC6F"])
    plt.ylabel("Accuracy")
    plt.title("Model Comparison: Audio vs Video vs Fusion")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy_comparison.png")
    plt.show()

    print("\n✅ Training completed. Figures saved to /figures")


if __name__ == "__main__":
    main()
