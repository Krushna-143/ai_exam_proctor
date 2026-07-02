"""
Generate Performance Metrics Graphs for Project Report.
Trains the model fresh and produces:
  1. Confusion Matrix (Heatmap)
  2. Classification Report Heatmap (Precision/Recall/F1 per class)
  3. ROC Curve (One-vs-Rest)
  4. Precision-Recall Curve
  5. Training Accuracy vs Cross-Validation Accuracy
  6. Learning Curve

Run: conda run -n classroom_ai python backend/training/generate_performance_metrics.py
Output: docs/graphs/ directory
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_curve, auc, precision_recall_curve, average_precision_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize

# ── Paths ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(BASE_DIR, "docs", "graphs")
DATASET_PATH = os.path.join(BASE_DIR, "datasets", "head_pose_data", "head_pose_dataset.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURE_COLS = [
    "yaw", "pitch", "roll", "abs_yaw", "abs_pitch",
    "head_deviation", "yaw_pitch_ratio", "is_lateral",
]

# Color palette
COLORS = ["#6366f1", "#ec4899", "#22c55e", "#f97316", "#ef4444", "#8b5cf6"]


def train_and_evaluate():
    """Train the model and return all evaluation data."""
    print("📊 Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLS].values
    y = df["label"].values

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    classes = encoder.classes_
    n_classes = len(classes)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded,
    )

    print(f"🔧 Training Gradient Boosting on {len(X_train)} samples...")
    clf = GradientBoostingClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"   ✅ Test Accuracy: {accuracy:.4f}")

    return {
        "clf": clf, "X_scaled": X_scaled, "y_encoded": y_encoded,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "y_pred": y_pred, "y_proba": y_proba,
        "classes": classes, "n_classes": n_classes,
        "accuracy": accuracy, "encoder": encoder,
    }


# ═══════════════════════════════════════════════════════════
# GRAPH 1: Confusion Matrix Heatmap
# ═══════════════════════════════════════════════════════════
def plot_confusion_matrix(data):
    cm = confusion_matrix(data["y_test"], data["y_pred"])
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=data["classes"], yticklabels=data["classes"])
    axes[0].set_title("Confusion Matrix (Counts)", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Predicted Label", fontsize=12)
    axes[0].set_ylabel("True Label", fontsize=12)

    # Normalized (percentages)
    sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap="Purples", ax=axes[1],
                xticklabels=data["classes"], yticklabels=data["classes"])
    axes[1].set_title("Confusion Matrix (Normalized)", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Predicted Label", fontsize=12)
    axes[1].set_ylabel("True Label", fontsize=12)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


# ═══════════════════════════════════════════════════════════
# GRAPH 2: Classification Report Heatmap
# ═══════════════════════════════════════════════════════════
def plot_classification_report(data):
    report = classification_report(data["y_test"], data["y_pred"],
                                   target_names=data["classes"], output_dict=True)

    # Build DataFrame for heatmap
    metrics_df = pd.DataFrame({
        cls: {
            "Precision": report[cls]["precision"],
            "Recall": report[cls]["recall"],
            "F1-Score": report[cls]["f1-score"],
        }
        for cls in data["classes"]
    }).T

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(metrics_df, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0.8, vmax=1.0,
                linewidths=1, linecolor="white", ax=ax)
    ax.set_title("Classification Report — Per-Class Metrics", fontsize=14, fontweight="bold")
    ax.set_ylabel("Class", fontsize=12)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "classification_report_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


# ═══════════════════════════════════════════════════════════
# GRAPH 3: ROC Curve (One-vs-Rest)
# ═══════════════════════════════════════════════════════════
def plot_roc_curve(data):
    y_test_bin = label_binarize(data["y_test"], classes=range(data["n_classes"]))
    y_proba = data["y_proba"]

    fig, ax = plt.subplots(figsize=(10, 8))

    for i, cls_name in enumerate(data["classes"]):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        color = COLORS[i % len(COLORS)]
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{cls_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=13, fontweight="bold")
    ax.set_title("ROC Curve — One-vs-Rest (Head Pose Classifier)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([-0.02, 1.0])
    ax.set_ylim([0.0, 1.05])

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "roc_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


# ═══════════════════════════════════════════════════════════
# GRAPH 4: Precision-Recall Curve
# ═══════════════════════════════════════════════════════════
def plot_precision_recall_curve(data):
    y_test_bin = label_binarize(data["y_test"], classes=range(data["n_classes"]))
    y_proba = data["y_proba"]

    fig, ax = plt.subplots(figsize=(10, 8))

    for i, cls_name in enumerate(data["classes"]):
        precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_proba[:, i])
        avg_prec = average_precision_score(y_test_bin[:, i], y_proba[:, i])
        color = COLORS[i % len(COLORS)]
        ax.plot(recall, precision, color=color, lw=2,
                label=f"{cls_name} (AP = {avg_prec:.3f})")

    ax.set_xlabel("Recall", fontsize=13, fontweight="bold")
    ax.set_ylabel("Precision", fontsize=13, fontweight="bold")
    ax.set_title("Precision-Recall Curve (Head Pose Classifier)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "precision_recall_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


# ═══════════════════════════════════════════════════════════
# GRAPH 5: Learning Curve
# ═══════════════════════════════════════════════════════════
def plot_learning_curve(data):
    print("  ⏳ Computing learning curve (this may take a minute)...")

    train_sizes, train_scores, val_scores = learning_curve(
        GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42),
        data["X_scaled"], data["y_encoded"],
        train_sizes=np.linspace(0.1, 1.0, 8),
        cv=5, scoring="accuracy", n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                     alpha=0.15, color="#6366f1")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                     alpha=0.15, color="#22c55e")
    ax.plot(train_sizes, train_mean, "o-", color="#6366f1", lw=2, label="Training Accuracy")
    ax.plot(train_sizes, val_mean, "o-", color="#22c55e", lw=2, label="Validation Accuracy")

    ax.set_xlabel("Training Set Size", fontsize=13, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=13, fontweight="bold")
    ax.set_title("Learning Curve — Head Pose Classifier", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_ylim([0.8, 1.02])

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "learning_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


# ═══════════════════════════════════════════════════════════
# GRAPH 6: Cross-Validation Scores Box Plot
# ═══════════════════════════════════════════════════════════
def plot_cross_validation(data):
    print("  ⏳ Computing cross-validation scores...")

    models = {
        "Gradient\nBoosting": GradientBoostingClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42
        ),
    }

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier

    models["Random\nForest"] = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    models["SVM\n(RBF)"] = SVC(kernel="rbf", random_state=42)
    models["KNN\n(k=5)"] = KNeighborsClassifier(n_neighbors=5)

    all_scores = []
    model_names = []

    for name, model in models.items():
        scores = cross_val_score(model, data["X_scaled"], data["y_encoded"], cv=5, scoring="accuracy")
        all_scores.append(scores)
        model_names.append(name)
        print(f"    {name.replace(chr(10), ' ')}: {scores.mean():.4f} (±{scores.std():.4f})")

    fig, ax = plt.subplots(figsize=(10, 6))

    bp = ax.boxplot(all_scores, labels=model_names, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("Accuracy", fontsize=13, fontweight="bold")
    ax.set_title("Model Comparison — 5-Fold Cross-Validation", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim([0.85, 1.02])

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "cross_validation_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  Generating Performance Metrics Graphs")
    print("=" * 60)

    if not os.path.exists(DATASET_PATH):
        print(f"❌ Dataset not found: {DATASET_PATH}")
        sys.exit(1)

    data = train_and_evaluate()

    plot_confusion_matrix(data)
    plot_classification_report(data)
    plot_roc_curve(data)
    plot_precision_recall_curve(data)
    plot_learning_curve(data)
    plot_cross_validation(data)

    print(f"\n✅ All performance metrics graphs saved to: {OUTPUT_DIR}")
