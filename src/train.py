import os
import shutil
import argparse
import yaml
from ultralytics import YOLO

def train_model(config_path):
    # Load hyperparameters from config.yaml
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Centralized hyperparameters
    epochs = config['training']['epochs']
    batch_size = config['training']['batch_size']
    learning_rate = config['training']['learning_rate']
    img_size = config['training']['img_size']
    optimizer = config['training']['optimizer']
    device = config['training']['device']

    dataset_yaml = os.path.abspath(os.path.join(config['dataset']['output_dir'], "dataset.yaml"))
    if not os.path.exists(dataset_yaml):
        raise FileNotFoundError(
            f"Dataset YAML not found at {dataset_yaml}. Run 'python src/dataset.py --config {config_path}' first."
        )
    
    print("=" * 60)
    print("Initializing YOLOv8 Nano model with pre-trained weights (Transfer Learning)")
    print(f"Dataset config: {dataset_yaml}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Initial Learning rate: {learning_rate}")
    print(f"Image size: {img_size}")
    print(f"Optimizer: {optimizer}")
    print(f"Device: {device}")
    print("=" * 60)

    # Initialize model with pre-trained weights
    # If yolov8n.pt is not downloaded yet, it will automatically download it
    model = YOLO("yolov8n.pt")

    # Start fine-tuning / training
    # yolov8n.pt classification head is automatically adapted to config classes
    project_dir = os.path.abspath("runs/detect")
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        lr0=learning_rate,
        optimizer=optimizer,
        device=device,
        project=project_dir,
        name="train",
        exist_ok=True,
        workers=0  # set workers to 0 for Windows to avoid multiprocessing issues
    )

    print("Training finished successfully.")

    # Locate and copy best.pt weights to project root
    trainer_best = getattr(getattr(model, "trainer", None), "best", None)
    best_weights_src = str(trainer_best) if trainer_best else os.path.join(project_dir, "train", "weights", "best.pt")
    best_weights_dst = os.getenv("MODEL_PATH", "best.pt")
    if os.path.exists(best_weights_src):
        shutil.copy(best_weights_src, best_weights_dst)
        print(f"Successfully copied best weights to {os.path.abspath(best_weights_dst)}")
    else:
        print(f"Warning: Best weights not found at {best_weights_src}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    train_model(args.config)
