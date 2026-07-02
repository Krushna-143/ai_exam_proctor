"""
Model Evaluation Script
Evaluates all trained models and produces a comprehensive report.
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def evaluate_head_pose_model(model_dir, dataset_path):
    """Evaluate the head pose classifier."""
    from sklearn.metrics import classification_report, accuracy_score
    import joblib

    model_path = os.path.join(model_dir, "head_pose_classifier.pkl")
    encoder_path = os.path.join(model_dir, "head_pose_encoder.pkl")

    if not os.path.exists(model_path):
        print("⚠️  Head pose model not found. Run training first.")
        return None

    clf = joblib.load(model_path)
    encoder = joblib.load(encoder_path)

    df = pd.read_csv(dataset_path)
    X = df[["yaw", "pitch", "roll"]].values
    y = encoder.transform(df["label"].values)

    y_pred = clf.predict(X)

    report = classification_report(y, y_pred, target_names=encoder.classes_, output_dict=True)
    accuracy = accuracy_score(y, y_pred)

    return {
        "model": "Head Pose Classifier",
        "accuracy": round(accuracy, 4),
        "per_class": {cls: {
            "precision": round(report[cls]["precision"], 4),
            "recall": round(report[cls]["recall"], 4),
            "f1-score": round(report[cls]["f1-score"], 4),
            "support": report[cls]["support"],
        } for cls in encoder.classes_},
    }


def evaluate_object_detector(model_dir, data_yaml):
    """Evaluate the YOLOv8 object detector."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("⚠️  ultralytics not installed")
        return None

    # Try custom model first, fallback to pretrained
    custom_path = os.path.join(model_dir, "cheating_object_detector.pt")
    default_path = os.path.join(model_dir, "yolov8n.pt")

    model_path = custom_path if os.path.exists(custom_path) else default_path

    if not os.path.exists(model_path):
        model_path = "yolov8n.pt"

    model = YOLO(model_path)

    if os.path.exists(data_yaml):
        metrics = model.val(data=data_yaml, verbose=False)
        return {
            "model": "Object Detector (YOLOv8)",
            "model_path": model_path,
            "mAP50": round(float(metrics.box.map50), 4) if hasattr(metrics.box, 'map50') else 0,
            "mAP50-95": round(float(metrics.box.map), 4) if hasattr(metrics.box, 'map') else 0,
            "precision": round(float(metrics.box.mp), 4) if hasattr(metrics.box, 'mp') else 0,
            "recall": round(float(metrics.box.mr), 4) if hasattr(metrics.box, 'mr') else 0,
        }
    else:
        return {
            "model": "Object Detector (YOLOv8)",
            "model_path": model_path,
            "note": "No custom dataset for evaluation — using pretrained COCO weights",
        }


def evaluate_risk_scorer():
    """Evaluate the risk scoring engine with synthetic test cases."""
    from backend.scoring.risk_scorer import RiskScorer

    scorer = RiskScorer()

    test_cases = [
        {"name": "normal_behavior", "head": 0.1, "obj": 0.0, "move": 0.05, "inter": 0.0},
        {"name": "slight_looking", "head": 0.4, "obj": 0.0, "move": 0.1, "inter": 0.0},
        {"name": "phone_detected",  "head": 0.2, "obj": 0.8, "move": 0.1, "inter": 0.0},
        {"name": "whispering",      "head": 0.3, "obj": 0.0, "move": 0.2, "inter": 0.7},
        {"name": "full_cheating",   "head": 0.8, "obj": 0.9, "move": 0.6, "inter": 0.5},
    ]

    results = []
    for tc in test_cases:
        score = scorer.compute_score(
            student_id=1,
            head_pose_score=tc["head"],
            object_score=tc["obj"],
            movement_score=tc["move"],
            interaction_score=tc["inter"],
        )
        results.append({
            "scenario": tc["name"],
            "risk_score": score["risk_score"],
            "severity": score["severity"],
            "components": score["component_scores"],
        })

    return {
        "model": "Risk Scoring Engine",
        "test_cases": results,
        "weights": scorer.weights,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate all models")
    parser.add_argument("--models-dir", default="models", help="Models directory")
    parser.add_argument("--output", default="models/evaluation_report.json",
                       help="Output report path")
    args = parser.parse_args()

    print("=" * 60)
    print("  Model Evaluation Report")
    print("=" * 60)

    report = {"evaluations": []}

    # 1. Head Pose
    print("\n1️⃣  Head Pose Classifier")
    hp_dataset = "datasets/head_pose_dataset/head_pose_dataset.csv"
    if os.path.exists(hp_dataset):
        hp_result = evaluate_head_pose_model(args.models_dir, hp_dataset)
        if hp_result:
            report["evaluations"].append(hp_result)
            print(f"   Accuracy: {hp_result['accuracy']}")
    else:
        print("   ⚠️  Dataset not found — skipping")

    # 2. Object Detector
    print("\n2️⃣  Object Detector")
    obj_yaml = "datasets/object_detection_dataset/data.yaml"
    obj_result = evaluate_object_detector(args.models_dir, obj_yaml)
    if obj_result:
        report["evaluations"].append(obj_result)
        print(f"   {json.dumps(obj_result, indent=4)}")

    # 3. Risk Scorer
    print("\n3️⃣  Risk Scoring Engine")
    risk_result = evaluate_risk_scorer()
    report["evaluations"].append(risk_result)
    for tc in risk_result["test_cases"]:
        print(f"   {tc['scenario']:20s} → score={tc['risk_score']:.4f} ({tc['severity']})")

    # Save report
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Evaluation report saved → {args.output}")


if __name__ == "__main__":
    main()
