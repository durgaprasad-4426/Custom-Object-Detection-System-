import os
import json
import zipfile
import urllib.request
import random
import cv2
import numpy as np
import albumentations as A
import yaml
import argparse

# Category ID mapping: BCCD category IDs in JSON are 1 (Platelets), 2 (RBC), 3 (WBC).
# We map them to 0, 1, 2 for YOLO.
CATEGORY_MAP = {1: 0, 2: 1, 3: 2}

def download_and_extract(url, zip_path, extract_dir):
    """Downloads the dataset zip file and extracts it."""
    if not os.path.exists(zip_path):
        print(f"Downloading dataset from {url} to {zip_path}...")
        zip_dir = os.path.dirname(os.path.abspath(zip_path))
        os.makedirs(zip_dir, exist_ok=True)
        # Configure headers to mimic a browser request
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        tmp_zip = f"{zip_path}.tmp"
        try:
            urllib.request.urlretrieve(url, tmp_zip)
            os.replace(tmp_zip, zip_path)
        except Exception:
            if os.path.exists(tmp_zip):
                os.remove(tmp_zip)
            raise
        print("Download completed.")
    else:
        print(f"Zip file already exists at {zip_path}.")

    if not os.path.exists(extract_dir) or not os.listdir(extract_dir):
        print(f"Extracting {zip_path} to {extract_dir}...")
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print("Extraction completed.")
    else:
        print(f"Extracted directory already exists at {extract_dir}.")

def parse_coco_json(json_path, img_dir, classes=None):
    """Parses a COCO JSON file and returns image metadata and bounding boxes."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Build category ID -> YOLO class index mapping from COCO categories when possible
    category_map = {}
    if classes and 'categories' in data:
        class_to_idx = {name: idx for idx, name in enumerate(classes)}
        for cat in data['categories']:
            if cat.get('name') in class_to_idx:
                category_map[cat['id']] = class_to_idx[cat['name']]
    if not category_map:
        category_map = CATEGORY_MAP

    # Map image ID to image metadata
    images = {}
    for img in data['images']:
        images[img['id']] = {
            'file_name': img['file_name'],
            'width': img['width'],
            'height': img['height'],
            'boxes': [],
            'labels': [],
            'img_path': os.path.join(img_dir, img['file_name'])
        }

    # Map annotations to images
    for ann in data['annotations']:
        img_id = ann['image_id']
        cat_id = ann['category_id']
        if cat_id not in category_map:
            continue
        
        if img_id not in images:
            continue

        # COCO bbox: [xmin, ymin, width, height]
        xmin, ymin, w, h = ann['bbox']
        img_w = float(images[img_id]['width'])
        img_h = float(images[img_id]['height'])
        if img_w <= 0 or img_h <= 0:
            continue

        xmax = xmin + w
        ymax = ymin + h

        # Clip coordinates to image boundary
        xmin = max(0.0, min(float(xmin), img_w))
        ymin = max(0.0, min(float(ymin), img_h))
        xmax = max(0.0, min(float(xmax), img_w))
        ymax = max(0.0, min(float(ymax), img_h))

        # Ignore invalid boxes
        if xmax <= xmin or ymax <= ymin:
            continue

        images[img_id]['boxes'].append([xmin, ymin, xmax, ymax])
        images[img_id]['labels'].append(category_map[cat_id])

    return list(images.values())

def convert_to_yolo(boxes, labels, img_w, img_h):
    """Converts absolute box coordinates [xmin, ymin, xmax, ymax] to normalized YOLO [class_id, x_center, y_center, width, height]."""
    if img_w <= 0 or img_h <= 0:
        return []
    yolo_data = []
    for box, label in zip(boxes, labels):
        xmin, ymin, xmax, ymax = box
        w = xmax - xmin
        h = ymax - ymin
        if w <= 0 or h <= 0:
            continue
        x_center = xmin + w / 2.0
        y_center = ymin + h / 2.0

        # Normalize and clamp coordinates to [0.0, 1.0]
        x_center = max(0.0, min(1.0, x_center / img_w))
        y_center = max(0.0, min(1.0, y_center / img_h))
        w = max(0.0, min(1.0, w / img_w))
        h = max(0.0, min(1.0, h / img_h))

        if w <= 0 or h <= 0:
            continue

        yolo_data.append([int(label), x_center, y_center, w, h])
    return yolo_data

def get_augmentations():
    """Defines the Albumentations pipeline for training set data augmentation."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.5)
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))

def process_dataset(config_path):
    """Main processing function to download, parse, split, augment, and save dataset."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    raw_zip_url = config['dataset']['raw_zip_url']
    raw_dir = config['dataset']['raw_dir']
    output_dir = config['dataset']['output_dir']
    classes = config['dataset']['classes']
    
    zip_path = os.path.join(output_dir, "raw.zip")
    download_and_extract(raw_zip_url, zip_path, raw_dir)

    # Identify the COCO files in the train, valid, test directories
    samples = []
    splits_to_parse = ["train", "valid", "test"]
    for split in splits_to_parse:
        split_dir = os.path.join(raw_dir, split)
        json_file = os.path.join(split_dir, "_annotations.coco.json")
        if os.path.exists(json_file):
            print(f"Parsing COCO JSON: {json_file}")
            split_samples = parse_coco_json(json_file, split_dir, classes=classes)
            samples.extend(split_samples)

    print(f"Total samples parsed: {len(samples)}")

    if len(samples) == 0:
        raise ValueError("No images or annotations found in raw directory!")

    # Sort samples deterministically across platforms
    samples.sort(key=lambda x: (x["img_path"], x["file_name"]))
    random.seed(42)
    random.shuffle(samples)

    total_samples = len(samples)
    train_end = int(0.70 * total_samples)
    val_end = int(0.85 * total_samples)

    splits = {
        "train": samples[:train_end],
        "val": samples[train_end:val_end],
        "test": samples[val_end:]
    }

    print(f"Split distribution: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")

    # Define augmentation pipeline
    transform = get_augmentations()

    # Save splits
    for split_name, split_samples in splits.items():
        split_img_dir = os.path.join(output_dir, split_name, "images")
        split_lbl_dir = os.path.join(output_dir, split_name, "labels")
        os.makedirs(split_img_dir, exist_ok=True)
        os.makedirs(split_lbl_dir, exist_ok=True)

        for i, sample in enumerate(split_samples):
            img = cv2.imread(sample["img_path"])
            if img is None:
                print(f"Warning: Failed to read image {sample['img_path']}")
                continue

            boxes = sample["boxes"]
            labels = sample["labels"]

            # Apply augmentations only for training set
            if split_name == "train" and len(boxes) > 0:
                try:
                    augmented = transform(image=img, bboxes=boxes, class_labels=labels)
                    img = augmented["image"]
                    boxes = augmented["bboxes"]
                    labels = augmented["class_labels"]
                except Exception as e:
                    # Fallback to original if augmentation fails
                    print(f"Warning: Augmentation failed for {sample['file_name']} ({e}). Using original sample.")
                    boxes = sample["boxes"]
                    labels = sample["labels"]

            # Save processed image
            out_img_name = f"{split_name}_{i}_{sample['file_name']}"
            out_img_path = os.path.join(split_img_dir, out_img_name)
            cv2.imwrite(out_img_path, img)

            # Save labels in YOLO format
            out_lbl_name = os.path.splitext(out_img_name)[0] + ".txt"
            out_lbl_path = os.path.join(split_lbl_dir, out_lbl_name)

            h_img, w_img = img.shape[:2]
            yolo_boxes = convert_to_yolo(boxes, labels, w_img, h_img)

            with open(out_lbl_path, 'w') as lf:
                for yb in yolo_boxes:
                    # yb: [class_id, x_center, y_center, w, h]
                    lf.write(f"{int(yb[0])} {yb[1]:.6f} {yb[2]:.6f} {yb[3]:.6f} {yb[4]:.6f}\n")

    # Create dataset.yaml for YOLOv8
    yolo_yaml = {
        "path": os.path.abspath(output_dir),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(classes),
        "names": {i: name for i, name in enumerate(classes)}
    }
    yolo_yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yolo_yaml_path, 'w') as yf:
        yaml.dump(yolo_yaml, yf, default_flow_style=False)
    
    print(f"Dataset preparation complete. YOLO yaml saved to {yolo_yaml_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    process_dataset(args.config)
