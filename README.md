# KOMI: Forensic Blood Pattern Analysis + Object Detection

This project combines traditional computer vision with modern deep learning to analyze crime-scene imagery. It detects and classifies blood pattern regions (pool, drip, smear, splatter), identifies scene objects/weapons (knife, handgun, rope, glass, hammer, etc.), produces an annotated image, and optionally generates a structured plain‑text forensic report using the OpenAI API.

## Key Features
- Blood pattern detection via HSV thresholding + morphological operations
- Heuristic classification of blood regions (pool, drip, smear, splatter) using contour metrics
- Object detection using YOLOv8 (crime‑scene trained models with fallback to COCO)
- Smart label normalization and cross‑model IoU matching to improve class names
- Annotated PNG output (base64) and a human‑readable forensic report text
- Training endpoint to fine‑tune YOLOv8 models on provided datasets

## Project Structure
- Backend (FastAPI): forensic analysis, training, and inference
- Models: best weights saved after training
- Datasets: two Roboflow datasets for (1) crime‑scene objects and (2) blood patterns
- Frontend (Vite + React): optional UI layer (in `frontend/`)

Relevant backend entrypoint: <mcfile name="main.py" path="/Users/shresthjindal/Desktop/komi/backend/app/main.py"></mcfile>

## Datasets
Two datasets are included and referenced for training/inference:

1) Crime Scene Objects
- Path: `crime scene.v7i.yolov8/data.yaml`
- Classes (nc=13): Blood, Finger‑print, Glass, Hammer, Handgun, Human‑body, Human‑hair, Human‑hand, Knife, Rope, Shoe‑print, Shotgun, Victim
- Source: Roboflow (CC BY 4.0)

2) Passive and Transfer Blood Stains
- Path: `Passive and transfer stains.v2-thesis-datasets-v2.yolov8 (1)/data.yaml`
- Classes (nc=6): Bloodflow, Droplet, Pattern, Pool, Swiping, Wiping
- Source: Roboflow (CC BY 4.0)

### Dataset Overview Table
| Dataset | Classes (count) | Example Classes |
|---|---:|---|
| Crime Scene Objects | 13 | Knife, Handgun, Shotgun, Rope, Glass, Hammer, Blood |
| Passive/Transfer Stains | 6 | Pool, Droplet, Wiping, Swiping, Pattern |

## Algorithms & Pipeline
### Blood Region Detection and Classification
| Step | Method | Details |
|---|---|---|
| Preprocess | HSV threshold (two red ranges) | Lower (0–10°), Upper (160–180°); tune S/V thresholds for robustness |
| Cleanup | Morphology (open, close, dilate) | Elliptical kernel; remove noise, close gaps, grow regions |
| Contours | `cv2.findContours` | Extract external contours from the mask |
| Metrics | Area, Perimeter, Aspect Ratio, Circularity | Circularity = 4πA/P², PCA/Ellipse for orientation angle |
| Direction | Discretized orientation | Bucket into E/NE/N/NW/W/SW/S/SE |
| Classification | Heuristics | Pool (large, roundish), Drip (small, circular), Smear (elongated), Splatter (else) |

### Object Detection
| Step | Method | Details |
|---|---|---|
| Preprocess | CLAHE + unsharp mask | Boost local contrast for low‑light scenes |
| Primary model | YOLOv8 (trained if available) | Auto‑selects crime/stains model; falls back to generic COCO weights |
| Class filtering | Aliases for weapons/scene objects | e.g., knife, handgun/pistol/gun, shotgun, hammer, glass, bottle, wallet, rope |
| Fallback | Retry with CPU + lower conf | Improves recall when GPU/MPS is unavailable |
| Cross‑check | IoU match with generic COCO | If overlapping boxes disagree, adopt generic class name when confidence supports it |
| Label normalization | Post‑processing | Map aliases to canonical names (Handgun, Knife, Rope, etc.) |

### Outputs
- Annotated image as base64 PNG
- Structured JSON report (counts, regions, objects)
- Optional plain‑text forensic report via OpenAI

## Technology Stack
- FastAPI, Uvicorn
- Ultralytics YOLOv8, PyTorch, Torchvision
- OpenCV, NumPy, Pillow
- OpenAI Python SDK (report generation)
- python‑dotenv for environment management

Backend dependencies are defined in <mcfile name="requirements.txt" path="/Users/shresthjindal/Desktop/komi/backend/requirements.txt"></mcfile>.

## Setup & Installation
### Prerequisites
- Python 3.10+
- Node.js 18+ (if using the frontend)
- Optional GPU/MPS for faster training/inference

### Backend
1. Create & activate a virtual environment (optional)
2. Install dependencies:
   - `pip install -r backend/requirements.txt`
3. Configure environment variables in `backend/.env`:
   - `OPENAI_API_KEY=your_key_here`
   - `OPENAI_MODEL=gpt-4o-mini` (or another supported model)
4. Run the server:
   - `python backend/app/main.py`
   - Server starts at `http://0.0.0.0:8000`

### Frontend (Optional)
1. `cd frontend`
2. `npm install`
3. `npm run dev`
4. Configure the frontend to call `http://localhost:8000` for API requests

## API Usage
Base URL: `http://localhost:8000`

### Health Check
- `GET /health`
- Response: `{ "status": "ok" }`

### Train Models
- `POST /train`
- Body (JSON):
```json
{
  "dataset": "both",            // "crime" | "stains" | "both"
  "model": "yolov8m",           // e.g., yolov8n, yolov8m
  "epochs": 150,
  "imgsz": 640,
  "batch": 16,
  "workers": 2,
  "device": null,                // auto: CUDA->MPS->CPU
  "hparams": {
    "patience": 50,
    "cos_lr": true,
    "lr0": 0.01,
    "lrf": 0.1,
    "mixup": 0.0,
    "mosaic": 0.7,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4
  },
  "force": false                 // retrain even if model exists
}
```
- Response examples:
  - Training started: `{ "status": "started", "message": "Training has started in background" }`
  - Skipped (already trained):
    ```json
    {
      "status": "skipped",
      "message": "Models already trained for requested dataset(s)",
      "trained": {
        "crime": "backend/models/crime_yolov8m.pt",
        "stains": "backend/models/stains_yolov8m.pt"
      }
    }
    ```

### Analyze Image
- `POST /analyze` (multipart/form‑data)
  - Field: `file` = image (PNG/JPG)
- Response (simplified):
```json
{
  "report": {
    "summary": {
      "total_regions": 12,
      "patterns_count": {"pool": 1, "drip": 3, "smear": 2, "splatter": 6},
      "total_objects": 3,
      "objects_by_class": {"Knife": 1, "Handgun": 1, "Glass": 1}
    },
    "regions": [
      {
        "pattern": "splatter",
        "area": 732.4,
        "metrics": {
          "angle_degrees": 43.1,
          "direction": "NE",
          "distance": 128,
          "speed_category": "high"
        },
        "interpretation": "Impact spatter from force; small fast‑moving droplets."
      }
      // ... more regions ...
    ],
    "objects": [
      {
        "class": "Knife",
        "confidence": 0.81,
        "bbox": [120.3, 98.5, 200.1, 140.2]
      }
      // ... more objects ...
    ]
  },
  "report_text": "Overview: The image depicts ... Recommendations: ...",
  "annotated_image_png_base64": "iVBORw0KGgoAAA..." // base64 PNG
}
```

## Example Commands
### cURL: Analyze
```bash
curl -X POST \
  -F "file=@/path/to/your/image.jpg" \
  http://localhost:8000/analyze
```

### cURL: Train (crime only)
```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"dataset":"crime","model":"yolov8m","epochs":100,"imgsz":640}'
```

## Model Selection & Fallback
- Primary model: auto‑selects available trained weights (e.g., `backend/models/crime_yolov8m_latest.pt`)
- Generic model: falls back to `yolov8m.pt`/`yolov8n.pt` (COCO) if trained weights not found
- Cross‑labeling: IoU matching re‑labels primary detections using generic names when confidence supports it

## Notes & Tips
- Set `OPENAI_API_KEY` in `backend/.env` to enable text report generation; otherwise `report_text` may be null
- For better detection performance, provide high‑resolution, well‑lit images
- GPU (CUDA) or Apple MPS can significantly speed up training/inference; device selection is automatic

## Acknowledgments
- Datasets from Roboflow communities (licensed CC BY 4.0)
- Ultralytics YOLOv8
- OpenCV contributors

## License
This repository uses datasets under CC BY 4.0 and open‑source libraries. Ensure compliance with dataset and library licenses when distributing models or results.