import os
import cv2
import numpy as np
import yaml
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from ultralytics import YOLO

app = FastAPI(
    title="Custom Object Detection API",
    description="REST API for detecting blood cells (RBC, WBC, Platelets) in images using YOLOv8.",
    version="1.0"
)

# Load config to get class names
CONFIG_PATH = "config.yaml"
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)
    CLASS_NAMES = config['dataset']['classes']
else:
    CLASS_NAMES = ["Platelets", "RBC", "WBC"]

# Load model weights
weights_path = "best.pt"
if not os.path.exists(weights_path):
    print(f"Warning: model weights not found at {weights_path}, loading default yolov8n.pt")
    model = YOLO("yolov8n.pt")
else:
    print(f"Loading custom model weights from {weights_path}...")
    model = YOLO(weights_path)

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model": "YOLOv8 Nano (Fine-tuned on BCCD)",
        "classes": CLASS_NAMES
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Exposes POST endpoint for cell detection.
    
    Accepts an uploaded image file (multipart/form-data).
    Returns predictions containing labels, confidence scores, and bounding boxes.
    """
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        # Read uploaded image bytes
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image payload.")

        # Run inference using the loaded model on CPU
        results = model.predict(img, device="cpu", conf=0.25)[0]

        predictions = []
        for box in results.boxes:
            # Bounding box coordinates: [x_min, y_min, x_max, y_max]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "Unknown"

            predictions.append({
                "class": class_name,
                "confidence": round(conf, 4),
                "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            })

        return JSONResponse(status_code=200, content={"predictions": predictions})

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
