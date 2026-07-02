# =====================================================================
#  AI Exam Proctor — Train YOLOv8 Phone/Book Detector (Google Colab)
# =====================================================================
#
#  STEP-BY-STEP:
#  1. Download images: python datasets/download_real_images.py
#  2. Annotate with Roboflow (app.roboflow.com) → export as YOLOv8
#  3. Upload exported dataset ZIP to Google Drive
#  4. Open this script in Colab and run each cell
#
#  OR use auto-annotation with the pretrained model (Cell 3B)
# =====================================================================


# ─────────────────────────────────────────────────────────────
# CELL 1: Setup
# ─────────────────────────────────────────────────────────────
# Run this cell first

"""
!pip install ultralytics --quiet
!pip install roboflow --quiet

import os
from google.colab import drive
drive.mount('/content/drive')

print("✅ Setup complete")
"""


# ─────────────────────────────────────────────────────────────
# CELL 2: Load Dataset
# ─────────────────────────────────────────────────────────────
# Option A: From Google Drive (if you annotated with Roboflow and uploaded)

"""
import zipfile, os

# UPDATE this path to your dataset ZIP location in Google Drive
ZIP_PATH = "/content/drive/MyDrive/ai_exam_proctor/phone_book_dataset.zip"
DATASET_DIR = "/content/phone_book_dataset"

if os.path.exists(ZIP_PATH):
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(DATASET_DIR)
    print(f"✅ Dataset extracted to {DATASET_DIR}")
else:
    print(f"❌ ZIP not found at: {ZIP_PATH}")
    print("   Upload your annotated dataset ZIP to Google Drive first")

# Verify structure
for split in ["train", "val", "test"]:
    img_dir = os.path.join(DATASET_DIR, split, "images")
    lbl_dir = os.path.join(DATASET_DIR, split, "labels")
    if os.path.exists(img_dir):
        n = len(os.listdir(img_dir))
        print(f"  {split}: {n} images")
"""


# ─────────────────────────────────────────────────────────────
# CELL 2B: Load from Roboflow directly (alternative)
# ─────────────────────────────────────────────────────────────

"""
from roboflow import Roboflow

# Get your API key from https://app.roboflow.com/settings/api
rf = Roboflow(api_key="YOUR_API_KEY_HERE")

# Replace with your project details
project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT")
dataset = project.version(1).download("yolov8")

DATASET_DIR = dataset.location
print(f"✅ Dataset downloaded: {DATASET_DIR}")
"""


# ─────────────────────────────────────────────────────────────
# CELL 3: Create data.yaml (if not already present)
# ─────────────────────────────────────────────────────────────

"""
import os

yaml_path = os.path.join(DATASET_DIR, "data.yaml")

# Update data.yaml with correct paths
with open(yaml_path, "w") as f:
    f.write(f"path: {DATASET_DIR}\\n")
    f.write("train: train/images\\n")
    f.write("val: val/images\\n")
    f.write("test: test/images\\n")
    f.write("\\n")
    f.write("nc: 2\\n")
    f.write("names: ['phone', 'book']\\n")

print(f"✅ data.yaml created: {yaml_path}")
with open(yaml_path) as f:
    print(f.read())
"""


# ─────────────────────────────────────────────────────────────
# CELL 3B: Auto-Annotate with Pretrained Model (OPTIONAL)
# ─────────────────────────────────────────────────────────────
# If you downloaded raw images but haven't annotated them yet,
# use the pretrained YOLOv8s to auto-generate labels

"""
from ultralytics import YOLO
import os, shutil, random

# Load pretrained model
model = YOLO("yolov8s.pt")

# COCO class IDs: 67 = cell phone, 73 = book
PHONE_ID = 67
BOOK_ID = 73
CLASS_MAP = {PHONE_ID: 0, BOOK_ID: 1}  # Remap to our 2-class dataset

RAW_PHONES_DIR = "/content/drive/MyDrive/ai_exam_proctor/object_detection_data/phones"
RAW_BOOKS_DIR = "/content/drive/MyDrive/ai_exam_proctor/object_detection_data/books"
DATASET_DIR = "/content/phone_book_dataset"

# Create dataset structure
for split in ["train", "val", "test"]:
    os.makedirs(f"{DATASET_DIR}/{split}/images", exist_ok=True)
    os.makedirs(f"{DATASET_DIR}/{split}/labels", exist_ok=True)

def auto_annotate(img_dir, class_name, target_cls_id):
    \"\"\"Auto-annotate images using pretrained model.\"\"\"
    images = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    random.shuffle(images)
    
    n = len(images)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    
    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train+n_val],
        "test": images[n_train+n_val:],
    }
    
    annotated = 0
    for split, split_images in splits.items():
        for img_name in split_images:
            img_path = os.path.join(img_dir, img_name)
            results = model.predict(img_path, conf=0.3, verbose=False,
                                     classes=[PHONE_ID, BOOK_ID])
            
            # Generate YOLO label
            label_lines = []
            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    coco_id = int(box.cls[0])
                    if coco_id in CLASS_MAP:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        img_w, img_h = r.orig_shape[1], r.orig_shape[0]
                        cx = ((x1 + x2) / 2) / img_w
                        cy = ((y1 + y2) / 2) / img_h
                        bw = (x2 - x1) / img_w
                        bh = (y2 - y1) / img_h
                        label_lines.append(f"{CLASS_MAP[coco_id]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            
            if not label_lines:
                # No detection — still include as negative example (empty label)
                # but only 20% of the time
                if random.random() > 0.2:
                    continue
            
            # Copy image
            dst_img = f"{DATASET_DIR}/{split}/images/{class_name}_{img_name}"
            shutil.copy2(img_path, dst_img)
            
            # Write label
            lbl_name = f"{class_name}_{os.path.splitext(img_name)[0]}.txt"
            with open(f"{DATASET_DIR}/{split}/labels/{lbl_name}", "w") as f:
                f.write("\\n".join(label_lines))
            
            annotated += 1
    
    return annotated

print("Auto-annotating phone images...")
n_phones = auto_annotate(RAW_PHONES_DIR, "phone", 0)
print(f"  ✅ Annotated {n_phones} phone images")

print("Auto-annotating book images...")  
n_books = auto_annotate(RAW_BOOKS_DIR, "book", 1)
print(f"  ✅ Annotated {n_books} book images")

# Create data.yaml
yaml_path = f"{DATASET_DIR}/data.yaml"
with open(yaml_path, "w") as f:
    f.write(f"path: {DATASET_DIR}\\n")
    f.write("train: train/images\\n")
    f.write("val: val/images\\n")
    f.write("test: test/images\\n\\n")
    f.write("nc: 2\\n")
    f.write("names: ['phone', 'book']\\n")

print(f"\\n✅ Dataset ready at {DATASET_DIR}")
for split in ["train", "val", "test"]:
    n = len(os.listdir(f"{DATASET_DIR}/{split}/images"))
    print(f"  {split}: {n} images")
"""


# ─────────────────────────────────────────────────────────────
# CELL 4: Train YOLOv8 Model
# ─────────────────────────────────────────────────────────────

"""
from ultralytics import YOLO

# Use YOLOv8s (small) — best speed/accuracy tradeoff
model = YOLO("yolov8s.pt")

yaml_path = f"{DATASET_DIR}/data.yaml"

results = model.train(
    data=yaml_path,
    epochs=80,
    imgsz=640,
    batch=16,           # T4 GPU: 16, A100: 32
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=5,
    warmup_momentum=0.8,
    augment=True,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    patience=20,
    project="runs/detect",
    name="phone_book_v2",
    exist_ok=True,
    verbose=True,
)

print("\\n✅ Training complete!")
"""


# ─────────────────────────────────────────────────────────────
# CELL 5: Evaluate
# ─────────────────────────────────────────────────────────────

"""
model = YOLO("runs/detect/phone_book_v2/weights/best.pt")
metrics = model.val(data=yaml_path, split="test")

print("\\n📊 Test Results:")
print(f"  mAP@50     : {metrics.box.map50:.4f}")
print(f"  mAP@50-95  : {metrics.box.map:.4f}")
print(f"  Precision  : {metrics.box.mp:.4f}")
print(f"  Recall     : {metrics.box.mr:.4f}")

names = model.names
print("\\n📊 Per-Class:")
for i, (p, r, ap50, ap) in enumerate(zip(
    metrics.box.p, metrics.box.r, metrics.box.ap50, metrics.box.ap
)):
    print(f"  {names[i]:10s}: P={p:.3f}  R={r:.3f}  AP50={ap50:.3f}")
"""


# ─────────────────────────────────────────────────────────────
# CELL 6: Test Predictions
# ─────────────────────────────────────────────────────────────

"""
import matplotlib.pyplot as plt
import os

test_dir = f"{DATASET_DIR}/test/images"
test_imgs = [f for f in os.listdir(test_dir) if f.endswith(('.jpg','.png'))][:6]

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
for idx, img_name in enumerate(test_imgs):
    img_path = os.path.join(test_dir, img_name)
    results = model.predict(img_path, conf=0.4, verbose=False)
    annotated = results[0].plot()
    ax = axes[idx // 3][idx % 3]
    ax.imshow(annotated[:, :, ::-1])
    ax.set_title(img_name[:25], fontsize=10)
    ax.axis("off")

plt.suptitle("YOLOv8 Phone/Book Detection", fontsize=16)
plt.tight_layout()
plt.savefig("detection_results.png", dpi=100)
plt.show()
"""


# ─────────────────────────────────────────────────────────────
# CELL 7: Download Trained Model
# ─────────────────────────────────────────────────────────────

"""
import shutil

best_pt = "runs/detect/phone_book_v2/weights/best.pt"
output = "phone_book_best.pt"

shutil.copy2(best_pt, output)
print(f"✅ Model saved: {output}")

# Save to Drive
drive_path = "/content/drive/MyDrive/ai_exam_proctor/models/phone_book_best.pt"
os.makedirs(os.path.dirname(drive_path), exist_ok=True)
shutil.copy2(best_pt, drive_path)
print(f"✅ Saved to Drive: {drive_path}")

# Download
from google.colab import files
files.download(output)
print("✅ Download started!")
"""


# ─────────────────────────────────────────────────────────────
# CELL 8: After Training Instructions
# ─────────────────────────────────────────────────────────────
#
# After downloading phone_book_best.pt from Colab:
#
# 1. Copy to your project:
#    cp ~/Downloads/phone_book_best.pt \
#       /path/to/ai_exam_proctor/backend/models/phone_book_best.pt
#
# 2. The object_detector.py will automatically detect and use it
#
# 3. Restart backend:
#    conda activate classroom_ai
#    python -m backend.app
