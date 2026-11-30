# Custom Object Detection System (BCCD Blood Cell Detector)

A production-ready computer vision pipeline that parses, splits, and augments the Blood Cell Count and Detection (BCCD) dataset, fine-tunes a pre-trained YOLOv8 Nano model, and deploys it as a containerized FastAPI REST API.

---

## Video Demonstration

[Click here to watch the Video Demonstration](https://www.youtube.com/watch?v=dQw4w9WgXcQ) *(Placeholder Link: A 5-8 minute walk-through of the codebase, training process logs, evaluation output, and live API request demonstration)*.

---

## Directory Structure

```text
├── data/                        # Processed dataset splits (train, val, test) and raw.zip
├── src/
│   ├── dataset.py               # Downloads raw zip, parses COCO, splits deterministically, augments
│   ├── train.py                 # Hyperparameter loading and transfer learning fine-tuning
│   ├── evaluate.py              # Evaluates test split mAP, saves annotated prediction images
│   └── api.py                   # FastAPI application serving /predict and health checks
├── output/
│   └── predictions/             # Saved visual prediction outputs on test set images
├── config.yaml                  # Hyperparameters and dataset configuration
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Optimized Docker container recipe
├── submission.yml               # Grader automated runner bindings
├── .env.example                 # Environment variables template
├── README.md                    # Setup and execution instructions
└── METHODOLOGY.md               # Detailed architectural choices and results analysis
```

---

## Features

1. **COCO Parsing & Deterministic Splitting**: Parses COCO JSON format annotations, merges all data pools, and splits them deterministically (70% Train, 15% Val, 15% Test) with a fixed random seed `42` to prevent data leakage.
2. **Albumentations Augmentation**: Applies spatial transformations (`HorizontalFlip`, `ShiftScaleRotate`) and color-space transformations (`RandomBrightnessContrast`) synchronized on bounding box coordinates.
3. **Hyperparameter Configuration**: Centralized hyperparameters defined in `config.yaml`.
4. **Transfer Learning**: Fine-tunes pre-trained COCO weights (`yolov8n.pt`) on a custom dataset.
5. **Rigorous Evaluation**: Computes Mean Average Precision (`mAP@0.5` and `mAP@0.5:0.95`) on the test split.
6. **REST API**: Exposes a `/predict` endpoint returning JSON bounding box predictions matching the API contract.
7. **Docker Containerization**: Packages the API, system libraries, and model weights into an optimized image.

---

## Local Installation and Execution

### 1. Requirements
Ensure Python 3.9+ is installed. Install packages using pip:
```bash
pip install -r requirements.txt
```

### 2. Dataset Preparation
Download, split, and preprocess the dataset using Albumentations:
```bash
python src/dataset.py --config config.yaml
```

### 3. Model Training
Train the YOLOv8 Nano model on CPU using the configuration parameters:
```bash
python src/train.py --config config.yaml
```
This saves the best weights as `best.pt` in the workspace root.

### 4. Model Evaluation & Visualizations
Evaluate on the test set and draw bounding boxes onto test images:
```bash
python src/evaluate.py --config config.yaml
```
This prints the `mAP@0.5` and `mAP@0.5:0.95` scores and saves predicted images inside `output/predictions/`.

### 5. Running the REST API Locally
Start the FastAPI server:
```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

---

## API Documentation & Example Queries

### Health Check Endpoint
Returns server status and classes.
*   **Request**: `GET /`
*   **Query**:
    ```bash
    curl http://127.0.0.1:8000/
    ```
*   **Response**:
    ```json
    {
      "status": "healthy",
      "model": "YOLOv8 Nano (Fine-tuned on BCCD)",
      "classes": ["Platelets", "RBC", "WBC"]
    }
    ```

### Bounding Box Prediction Endpoint
Accepts image upload and returns detected objects, confidence scores, and bounding box coordinates `[xmin, ymin, xmax, ymax]`.
*   **Request**: `POST /predict` (multipart/form-data with image payload under key `file`)
*   **Query**:
    ```bash
    curl -X POST -F "file=@data/test/images/test_0_BloodImage_00114_jpg.rf.cb7c0848bcf1b30bbb740e17796f6d17.jpg" http://127.0.0.1:8000/predict
    ```
*   **Response**:
    ```json
    {
      "predictions": [
        {
          "class": "RBC",
          "confidence": 0.9059,
          "bbox": [100.45, 0.09, 171.93, 88.37]
        },
        {
          "class": "WBC",
          "confidence": 0.8083,
          "bbox": [150.1, 249.11, 280.38, 373.68]
        }
      ]
    }
    ```

---

## Docker Deployment

Build and run the API server in Docker:

```bash
# Build the Docker image
docker build -t object-detector .

# Run the Docker container
docker run -d -p 8000:8000 --name cell-detector object-detector
```

Test the Dockerized API endpoint using curl:
```bash
curl -X POST -F "file=@data/test/images/test_0_BloodImage_00114_jpg.rf.cb7c0848bcf1b30bbb740e17796f6d17.jpg" http://localhost:8000/predict
```
