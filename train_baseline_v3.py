import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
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
OUTPUT_DIR = Path("figures_v3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# ========================================


def load_features(path):
    """Load feature CSVs and optionally apply PCA."""
    df = pd.read_csv(path)
    df.columns = ["actor", "emotion"] + [f"f{i}" for i in range(df.shape[1] - 2)]
    X = df.drop(["actor", "emotion"], axis=1).astype(float)
    y = df["emotion"]
    groups = df["actor"]

    # Dimensionality reduction for video and fusion
    if "video" in str(path) or "fusion" in str(path):
        print(f"🔹 Applying PCA to reduce dimensionality for {path.name} ...")
        pca = PCA(n_components=100, random_state=42)
        X = pca.fit_transform(X)

    return X, y, groups


def train_and_evaluate(name, X, y, groups):
    print(f"\n🎯 Training {name.upper()} model ...")

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # ======== Modal Normalization ========
    if name == "fusion":
        X_audio = X[:, :32] if X.shape[1] > 32 else X
        X_video = X[:, 32:] if X.shape[1] > 32 else np.zeros((X.shape[0], 1))

        # ======== Modal Normalization ========
        scaler_a = StandardScaler()
        scaler_v = StandardScaler()
        X_audio_scaled = scaler_a.fit_transform(X_audio)
        X_video_scaled = scaler_v.fit_transform(X_video)

        # Weaken weighting (1.5 times audio), no longer normalize overall
        X_scaled = np.hstack([1.5 * X_audio_scaled, X_video_scaled])

        # Simplify the MLP structure
        clf = MLPClassifier(hidden_layer_sizes=(128,), activation='relu',
                            solver='adam', max_iter=400, random_state=42)
    else:
        X_scaled = StandardScaler().fit_transform(X)
        clf = SVC(kernel="rbf", C=2, gamma="scale", random_state=42)
    # =============================

    # ======== Model Definition ========
    if name == "fusion":
        clf = MLPClassifier(hidden_layer_sizes=(256, 128), activation='relu',
                            solver='adam', max_iter=500, random_state=42)
    else:
        clf = SVC(kernel="rbf", C=2, gamma="scale", random_state=42)
    # ===========================

    # ======== Cross Validation ========
    gkf = GroupKFold(n_splits=4)
    acc_scores = cross_val_score(clf, X_scaled, y_enc, cv=gkf, groups=groups, scoring="accuracy")
    print(f"{name} CV Accuracy: {acc_scores.mean():.3f} ± {acc_scores.std():.3f}")
    # ===========================

    # ======== Final fit for visualization ========
    clf.fit(X_scaled, y_enc)
    preds = clf.predict(X_scaled)
    cm = confusion_matrix(y_enc, preds)

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{name.upper()} Confusion Matrix (Baseline 3)")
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

    # ======== Visual Comparison ========
    plt.figure(figsize=(6, 4))
    plt.bar(results.keys(), results.values(), color=["#5DADE2", "#58D68D", "#F4D03F"])
    plt.ylabel("Accuracy")
    plt.title("Model Comparison (Baseline 3: PCA + Weighted Fusion + MLP)")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy_comparison.png")
    plt.show()

    print("\n✅ Baseline 3 training completed. Figures saved to /figures_v3")


if __name__ == "__main__":
    main()
