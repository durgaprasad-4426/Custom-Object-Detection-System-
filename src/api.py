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

# Load config to get class names and device
CONFIG_PATH = os.getenv("CONFIG_PATH", "config.yaml")
DEFAULT_CLASSES = ["Platelets", "RBC", "WBC"]
DEVICE = "cpu"

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f) or {}
    CLASS_NAMES = config.get('dataset', {}).get('classes', DEFAULT_CLASSES)
    DEVICE = config.get('training', {}).get('device', "cpu")
else:
    CLASS_NAMES = DEFAULT_CLASSES

# Load model weights
weights_path = os.getenv("MODEL_PATH", "best.pt")
using_fallback_model = False
if not os.path.exists(weights_path):
    print(f"Warning: model weights not found at {weights_path}, loading default yolov8n.pt")
    model = YOLO("yolov8n.pt")
    using_fallback_model = True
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
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        # Read uploaded image bytes
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Empty image payload.")

        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image payload.")

        # Run inference using the loaded model
        results = model.predict(img, device=DEVICE, conf=0.25)[0]

        predictions = []
        if results.boxes is not None:
            for box in results.boxes:
                # Bounding box coordinates: [x_min, y_min, x_max, y_max]
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                if using_fallback_model and isinstance(getattr(model, "names", None), dict):
                    class_name = model.names.get(cls_id, "Unknown")
                elif 0 <= cls_id < len(CLASS_NAMES):
                    class_name = CLASS_NAMES[cls_id]
                else:
                    class_name = "Unknown"

                predictions.append({
                    "class": class_name,
                    "confidence": round(conf, 4),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
                })

        return JSONResponse(status_code=200, content={"predictions": predictions})

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    app_target = "src.api:app" if os.path.exists(os.path.join("src", "api.py")) else "api:app"
    uvicorn.run(app_target, host=host, port=port, reload=True)
