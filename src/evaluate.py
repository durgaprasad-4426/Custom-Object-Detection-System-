import os
import random
import cv2
import yaml
import argparse
from ultralytics import YOLO

def evaluate_model(config_path):
    # Load hyperparameters and dataset config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    classes = config['dataset']['classes']
    output_dir = config['dataset']['output_dir']
    device = config.get('training', {}).get('device', 'cpu')
    
    # Load the best trained model
    weights_path = os.getenv("MODEL_PATH", "best.pt")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Trained model weights not found at {weights_path}")
    
    print(f"Loading model weights from {weights_path}...")
    model = YOLO(weights_path)

    # 1. Calculate mAP on the Test set
    dataset_yaml = os.path.abspath(os.path.join(output_dir, "dataset.yaml"))
    if not os.path.exists(dataset_yaml):
        raise FileNotFoundError(
            f"Dataset YAML not found at {dataset_yaml}. Run 'python src/dataset.py --config {config_path}' first."
        )
    print(f"Evaluating model on test set using config: {dataset_yaml}")
    
    # Run validation on the test split
    metrics = model.val(
        data=dataset_yaml,
        split='test',
        device=device,
        project='runs/detect',
        name='val',
        exist_ok=True,
        workers=0
    )

    map50 = metrics.box.map50
    map50_95 = metrics.box.map

    print("=" * 60)
    print("EVALUATION METRICS ON TEST SET:")
    print(f"mAP@0.5: {map50:.4f}")
    print(f"mAP@0.5:0.95: {map50_95:.4f}")
    print("=" * 60)

    # 2. Visualizing Predictions
    test_img_dir = os.path.join(output_dir, "test", "images")
    if not os.path.exists(test_img_dir):
        print(f"Error: Test image directory not found at {test_img_dir}")
        return

    # List all images in test set
    test_images = [f for f in os.listdir(test_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if len(test_images) == 0:
        print("Warning: No images found in test image directory.")
        return

    # Choose a minimum of 5 images (reproducible selection via seed)
    random.seed(42)
    sample_size = min(len(test_images), 5)
    selected_images = random.sample(test_images, sample_size)

    output_pred_dir = os.path.join("output", "predictions")
    os.makedirs(output_pred_dir, exist_ok=True)

    print(f"Generating visual predictions for {sample_size} test images under {output_pred_dir}...")

    # Class colors: Platelets -> Green, RBC -> Red, WBC -> Blue
    colors = {
        0: (0, 255, 0),    # Platelets
        1: (0, 0, 255),    # RBC
        2: (255, 0, 0)     # WBC
    }

    for img_name in selected_images:
        img_path = os.path.join(test_img_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Run inference
        results = model.predict(img_path, conf=0.25, device=device)[0]

        # Draw predictions on image
        if results.boxes is not None:
            for box in results.boxes:
                # Box coordinates are x1, y1, x2, y2
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = classes[cls_id] if 0 <= cls_id < len(classes) else "Unknown"

                # Color selection based on class
                color = colors.get(cls_id, (0, 255, 255))  # yellow fallback

                # Draw bounding box
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                # Draw label and confidence
                label = f"{class_name} {conf:.2f}"
                (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                
                # Position label box
                if y1 - label_h - 10 >= 0:
                    text_y = y1 - 5
                    bg_y1, bg_y2 = y1 - label_h - 8, y1
                else:
                    text_y = y1 + label_h + 5
                    bg_y1, bg_y2 = y1, y1 + label_h + 8

                cv2.rectangle(img, (x1, bg_y1), (x1 + label_w + 6, bg_y2), color, -1)
                cv2.putText(img, label, (x1 + 3, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        # Save annotated image
        out_path = os.path.join(output_pred_dir, f"pred_{img_name}")
        cv2.imwrite(out_path, img)
        print(f"Saved annotated prediction: {out_path}")

    print("Evaluation and visualization completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    evaluate_model(args.config)
