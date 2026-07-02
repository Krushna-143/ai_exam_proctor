"""
Head Pose Classifier Training
==============================
Trains a classifier on head pose angle features (8 features).
Matches the feature set used by head_pose.py at runtime.

Classes: forward, looking_left, looking_right, looking_up,
         looking_down, looking_down_extreme
"""

import os
import sys
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FEATURE_COLS = [
    "yaw", "pitch", "roll", "abs_yaw", "abs_pitch",
    "head_deviation", "yaw_pitch_ratio", "is_lateral",
]


def load_dataset(csv_path):
    """Load head pose CSV dataset."""
    df = pd.read_csv(csv_path)
    print(f"📊 Loaded {len(df)} samples from {csv_path}")
    print(f"   Classes: {df['label'].value_counts().to_dict()}")
    return df


def train_model(csv_path, output_dir, model_type="gradient_boosting"):
    """
    Train and evaluate the head pose classifier.

    Args:
        csv_path: Path to head_pose_dataset.csv
        output_dir: Directory to save trained model
        model_type: 'random_forest' or 'gradient_boosting'
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    df = load_dataset(csv_path)
    X = df[FEATURE_COLS].values
    y = df["label"].values

    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded,
    )

    print(f"\n🔧 Training {model_type} classifier on {len(FEATURE_COLS)} features...")
    print(f"   Features: {FEATURE_COLS}")
    print(f"   Train: {len(X_train)} | Test: {len(X_test)}")

    # Train model
    if model_type == "gradient_boosting":
        clf = GradientBoostingClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
        )
    else:
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        )

    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n📈 Results:")
    print(f"   Accuracy: {accuracy:.4f}")
    print()
    print(classification_report(
        y_test, y_pred, target_names=encoder.classes_,
    ))

    # Cross-validation
    cv_scores = cross_val_score(clf, X_scaled, y_encoded, cv=5, scoring="accuracy")
    print(f"   Cross-validation: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n   Confusion Matrix:")
    for row_label, row in zip(encoder.classes_, cm):
        print(f"     {row_label:25s} {row}")

    # Feature importance
    print(f"\n   Feature Importance:")
    for name, imp in zip(FEATURE_COLS, clf.feature_importances_):
        bar = "█" * int(imp * 50)
        print(f"     {name:20s}: {imp:.4f} {bar}")

    # ── Save artifacts ────────────────────────────────────────
    model_path = os.path.join(output_dir, "head_pose_classifier.pkl")
    joblib.dump(clf, model_path)
    print(f"\n✅ Model saved     → {model_path}")

    scaler_path = os.path.join(output_dir, "head_pose_scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"✅ Scaler saved    → {scaler_path}")

    encoder_path = os.path.join(output_dir, "head_pose_label_encoder.pkl")
    joblib.dump(encoder, encoder_path)
    print(f"✅ Encoder saved   → {encoder_path}")

    # Save metrics
    metrics = {
        "model_type": model_type,
        "accuracy": round(accuracy, 4),
        "cv_mean": round(cv_scores.mean(), 4),
        "cv_std": round(cv_scores.std(), 4),
        "classes": list(encoder.classes_),
        "n_features": len(FEATURE_COLS),
        "features": FEATURE_COLS,
        "feature_importance": {
            name: round(float(imp), 4)
            for name, imp in zip(FEATURE_COLS, clf.feature_importances_)
        },
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }
    metrics_path = os.path.join(output_dir, "head_pose_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"✅ Metrics saved   → {metrics_path}")

    return clf, metrics


def main():
    parser = argparse.ArgumentParser(description="Train head pose classifier")
    parser.add_argument(
        "--dataset",
        default="datasets/head_pose_data/head_pose_dataset.csv",
        help="Path to head pose CSV dataset",
    )
    parser.add_argument(
        "--output",
        default="backend/models",
        help="Output directory for trained model",
    )
    parser.add_argument(
        "--model",
        choices=["random_forest", "gradient_boosting"],
        default="gradient_boosting",
        help="Classifier type",
    )
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        print(f"⚠️  Dataset not found at {args.dataset}")
        print("   Run datasets/generate_head_pose_dataset.py first.")
        sys.exit(1)

    train_model(args.dataset, args.output, args.model)


if __name__ == "__main__":
    main()
