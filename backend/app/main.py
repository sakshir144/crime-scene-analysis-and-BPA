from fastapi import FastAPI, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import logging
from typing import Dict, Any, Optional
from pathlib import Path
from ultralytics import YOLO
import shutil
from fastapi import UploadFile, File, HTTPException
import base64
import io
import math
import numpy as np
import cv2
from PIL import Image
import os
import json
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI

# Initialize OpenAI client and model from environment
load_dotenv()
openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
openai_client = OpenAI()
app = FastAPI(title="Model Trainer")

# Enable CORS for local dev (adjust as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok"}

# Ensure models directory exists
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Device auto-selection helper (prefers CUDA, then Apple MPS, else CPU)
try:
    import torch
except Exception:
    torch = None


def _auto_device(preferred: Optional[str] = None) -> str:
    if preferred:
        return preferred
    if torch is not None:
        try:
            if hasattr(torch, "cuda") and torch.cuda.is_available():
                return "0"
            # Apple MPS
            if (
                hasattr(torch, "backends")
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                return "mps"
        except Exception:
            pass
    return "cpu"

training_status: Dict[str, Any] = {
    "running": False,
    "progress": {},
    "error": None,
}


# Background training job implementation

def run_training(opts: Dict[str, Any]):
    try:
        need_crime = opts.get("need_crime", False)
        need_stains = opts.get("need_stains", False)
        model_variant = opts["model_variant"]
        epochs = int(opts["epochs"])  
        imgsz = int(opts["imgsz"])  
        batch = int(opts["batch"])  
        workers = int(opts["workers"])  
        device = opts["device"]
        hparams = opts.get("hparams", {})

        project_root = Path(__file__).resolve().parents[2]  # /komi
        crime_yaml = project_root / "crime scene.v7i.yolov8" / "data.yaml"
        stains_yaml = project_root / "Passive and transfer stains.v2-thesis-datasets-v2.yolov8 (1)" / "data.yaml"

        def train_one(data_yaml: Path, out_filename: str) -> Dict[str, str]:
            if not data_yaml.exists():
                raise FileNotFoundError(f"Dataset YAML not found at {data_yaml}")
            base = YOLO(f"{model_variant}.pt")
            base.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                workers=workers,
                device=device,
                **hparams,
            )
            # Find best weights
            save_dir = getattr(base, "trainer", None)
            best_path_local = None
            if save_dir and hasattr(save_dir, "save_dir"):
                best_candidate = Path(save_dir.save_dir) / "weights" / "best.pt"
                if best_candidate.exists():
                    best_path_local = best_candidate
            if best_path_local is None:
                runs_dir = project_root / "runs" / "detect"
                if runs_dir.exists():
                    candidates = sorted(runs_dir.glob("**/weights/best.pt"))
                    best_path_local = candidates[-1] if candidates else None
            if best_path_local is None:
                raise RuntimeError("Training completed but best.pt not found.")
            # Copy to models dir
            out_path = MODELS_DIR / out_filename
            shutil.copyfile(best_path_local, out_path)
            # Also update latest pointer for convenience
            latest_ptr = MODELS_DIR / f"{out_filename.replace('.pt','')}_latest.pt"
            shutil.copyfile(best_path_local, latest_ptr)
            return {"best": str(best_path_local), "model": str(out_path)}

        if need_crime:
            training_status["running"] = True
            training_status["progress"] = {}
            training_status["progress"]["crime"] = "training"
            train_one(crime_yaml, f"crime_{model_variant}.pt")
            training_status["progress"]["crime"] = "done"
        if need_stains:
            training_status["progress"]["stains"] = "training"
            train_one(stains_yaml, f"stains_{model_variant}.pt")
            training_status["progress"]["stains"] = "done"
    except Exception as e:
        print(f"[train background] Error: {e}")
        training_status["error"] = str(e)
    finally:
        training_status["running"] = False


@app.post("/train")
async def train_endpoint(background_tasks: BackgroundTasks, params: Dict[str, Any] = None):
    """Train YOLOv8 on the selected dataset(s) and persist best weights."""
    params = params or {}
    dataset = params.get("dataset", "both")  # options: "crime", "stains", "both"
    model_variant = params.get("model", "yolov8m")  # e.g., yolov8n, yolov8s, yolov8m, yolov8l
    epochs = int(params.get("epochs", 150))
    imgsz = int(params.get("imgsz", 640))
    batch = int(params.get("batch", 16))
    workers = int(params.get("workers", 2))
    device = _auto_device(params.get("device"))
    hparams = params.get("hparams", {})
    default_hparams = {
        "patience": 50,
        "cos_lr": True,
        "lr0": 0.01,
        "lrf": 0.1,
        "mixup": 0.0,
        "mosaic": 0.7,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
    }
    for k, v in default_hparams.items():
        hparams.setdefault(k, v)
    force = bool(params.get("force", False))

    need_crime = dataset in ("crime", "both")
    need_stains = dataset in ("stains", "both")
    crime_target = MODELS_DIR / f"crime_{model_variant}.pt"
    stains_target = MODELS_DIR / f"stains_{model_variant}.pt"
    if not force:
        if crime_target.exists():
            need_crime = False
        if stains_target.exists():
            need_stains = False

    if not need_crime and not need_stains:
        return JSONResponse({
            "status": "skipped",
            "message": "Models already trained for requested dataset(s)",
            "trained": {
                "crime": str(crime_target) if crime_target.exists() else None,
                "stains": str(stains_target) if stains_target.exists() else None,
            },
        })

    training_status.update({
        "running": True,
        "progress": {
            "crime": need_crime and "queued" or "skipped",
            "stains": need_stains and "queued" or "skipped",
        },
        "error": None,
    })
    background_tasks.add_task(
        run_training,
        {
            "need_crime": need_crime,
            "need_stains": need_stains,
            "model_variant": model_variant,
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "workers": workers,
            "device": device,
            "hparams": hparams,
        },
    )
    return JSONResponse({
        "status": "started",
        "message": "Training has started in background",
    })


# Helper to choose a model path for inference
def _choose_model_path() -> Optional[Path]:
    project_root = Path(__file__).resolve().parents[2]
    candidates = [
        MODELS_DIR / "crime_yolov8m_latest.pt",
        MODELS_DIR / "crime_yolov8n_latest.pt",
        MODELS_DIR / "stains_yolov8m_latest.pt",
        MODELS_DIR / "stains_yolov8n_latest.pt",
        Path(__file__).resolve().parents[1] / "yolov8m.pt",
        Path(__file__).resolve().parents[1] / "yolov8n.pt",
        project_root / "yolov8m.pt",
        project_root / "yolov8n.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

# Choose a generic YOLOv8 model path (COCO) for broad object detection
def _choose_generic_model_path() -> Optional[Path]:
    project_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path(__file__).resolve().parents[1] / "yolov8m.pt",
        Path(__file__).resolve().parents[1] / "yolov8n.pt",
        project_root / "yolov8m.pt",
        project_root / "yolov8n.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

# Simple IoU between two bounding boxes [x1,y1,x2,y2]
def _bbox_iou(b1, b2) -> float:
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a = max(0.0, (float(b1[2]) - float(b1[0]))) * max(0.0, (float(b1[3]) - float(b1[1])))
    b = max(0.0, (float(b2[2]) - float(b2[0]))) * max(0.0, (float(b2[3]) - float(b2[1])))
    union = a + b - inter
    return (inter / union) if union > 0.0 else 0.0


# Robust image decode to BGR ndarray
def _decode_image_bgr(content: bytes) -> np.ndarray:
    # Try PIL first (handles many formats and color modes)
    try:
        img = Image.open(io.BytesIO(content))
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        elif img.mode == "RGBA":
            # Drop alpha
            img = img.convert("RGB")
        rgb = np.array(img)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr
    except Exception as e:
        pass
    # Fallback to OpenCV imdecode
    try:
        npbuf = np.frombuffer(content, dtype=np.uint8)
        bgr = cv2.imdecode(npbuf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("OpenCV imdecode returned None")
        return bgr
    except Exception as e:
        raise ValueError(f"Failed to decode image: {e}")


# Helper to generate a human-readable forensic report using OpenAI
def _generate_detailed_report_text(report: Dict[str, Any]) -> Optional[str]:
    try:
        system_prompt = (
            "You are a forensic analysis assistant. Write a detailed, professional, and human-readable "
            "forensic report. Be clear and structured. Avoid JSON and code blocks. Use sections like: "
            "Overview, Blood Pattern Analysis, Object Detection, Interpretation, and Recommendations. "
            "Be conservative and avoid overclaiming when data is limited."
        )
        user_prompt = (
            "Based on the following structured findings, produce the report strictly in plain text.\n\n"
            f"Findings (JSON for your reference only):\n{json.dumps(report, indent=2)}\n\n"
            "Write the report now."
        )
        resp = openai_client.chat.completions.create(
            model=openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip() if resp and resp.choices else None
    except Exception as e:
        logging.error(f"OpenAI report generation failed: {e}")
        return None


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    # Decode image using robust pipeline
    try:
        content = await file.read()
        img_bgr = _decode_image_bgr(content)
    except Exception as e:
        logging.exception("Image decode error")
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 1) Detect blood-like regions via HSV red thresholding + morphology
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower1 = (0, 20, 50)
    upper1 = (10, 255, 255)
    lower2 = (160, 20, 50)
    upper2 = (180, 255, 255)
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # 2) Contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions = []
    patterns_count: Dict[str, int] = {}

    annotated = img_bgr.copy()
    cx_img = w / 2.0
    cy_img = h / 2.0

    def dir_bucket(ax: float) -> str:
        dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
        idx = int(((ax + 22.5) % 360) // 45)
        return dirs[idx]

    for c in contours:
        area = float(cv2.contourArea(c))
        if area < 60.0:
            continue  # skip tiny noise
        perimeter = float(cv2.arcLength(c, True))
        x, y, bw, bh = cv2.boundingRect(c)
        aspect_ratio = bw / bh if bh > 0 else 0.0
        circularity = (4.0 * math.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0

        # Centroid
        m = cv2.moments(c)
        if m["m00"] != 0:
            cx = m["m10"] / m["m00"]
            cy = m["m01"] / m["m00"]
        else:
            cx, cy = x + bw / 2.0, y + bh / 2.0

        # Orientation (angle of major axis)
        angle_degrees = 0.0
        try:
            if len(c) >= 5:
                ellipse = cv2.fitEllipse(c)
                angle_degrees = float(ellipse[2])
            else:
                data = c.reshape(-1, 2).astype(np.float32)
                mean, eigenvectors = cv2.PCACompute(data, mean=None)
                angle_degrees = (math.degrees(math.atan2(eigenvectors[0, 1], eigenvectors[0, 0])) + 360.0) % 360.0
        except Exception:
            angle_degrees = 0.0

        direction = dir_bucket(angle_degrees)
        distance = int(math.hypot(cx - cx_img, cy - cy_img))

        # 3) Heuristic classification
        pattern = "splatter"
        if area > 5000 and 0.5 <= circularity <= 1.2 and 0.5 <= aspect_ratio <= 2.0:
            pattern = "pool"
        elif aspect_ratio >= 2.0 and area >= 800:
            pattern = "smear"
        elif area < 800 and circularity >= 0.7:
            pattern = "drip"
        else:
            pattern = "splatter"

        speed_category = {
            "pool": "low",
            "drip": "low",
            "smear": "medium",
            "splatter": "high",
        }[pattern]

        interpretation_map = {
            "pool": "Blood accumulated at a location, likely low movement.",
            "drip": "Gravity-driven drops, possibly from a stationary source.",
            "smear": "Wiping or dragging motion across a surface.",
            "splatter": "Impact spatter from force; small fast-moving droplets.",
        }
        interpretation = interpretation_map.get(pattern, "")

        patterns_count[pattern] = patterns_count.get(pattern, 0) + 1
        regions.append({
            "pattern": pattern,
            "area": area,
            "metrics": {
                "angle_degrees": angle_degrees,
                "direction": direction,
                "distance": distance,
                "speed_category": speed_category,
            },
            "interpretation": interpretation,
        })

        # Annotate blood regions
        color = (0, 255, 0)
        cv2.drawContours(annotated, [c], -1, color, 2)
        label = f"{pattern} ({int(area)})"
        cv2.putText(annotated, label, (x, max(0, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)

    # 3) YOLO object detection (weapons/objects) regardless of blood detection
    objects = []
    try:
        # Prefer crime-specific model if present; also load a generic COCO model for name disambiguation
        primary_model_path = _choose_model_path()
        generic_model_path = _choose_generic_model_path()
        primary_model = YOLO(str(primary_model_path) if primary_model_path else str(generic_model_path) if generic_model_path else "yolov8n.pt")
        generic_model = YOLO(str(generic_model_path) if generic_model_path else str(primary_model_path) if primary_model_path else "yolov8n.pt")

        # Preprocess for low-contrast scenes (CLAHE + unsharp mask)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        lab2 = cv2.merge([l2, a, b])
        img_clahe = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
        blur = cv2.GaussianBlur(img_clahe, (0, 0), 1.0)
        img_bgr_pre = cv2.addWeighted(img_clahe, 1.5, blur, -0.5, 0)

        # Derive class filter for weapon/scene-object targets (case-insensitive + aliases)
        names_map = getattr(primary_model, "names", None)
        aliases = ["knife", "handgun", "pistol", "gun", "shotgun", "hammer", "glass", "bottle", "wallet", "rope"]
        classes_filter = None
        if isinstance(names_map, dict):
            items = [(i, str(n).lower()) for i, n in names_map.items()]
            classes_filter = [i for i, n in items if any(a in n for a in aliases)]
        elif isinstance(names_map, (list, tuple)):
            items = list(enumerate([str(n).lower() for n in names_map]))
            classes_filter = [i for i, n in items if any(a in n for a in aliases)]
        else:
            classes_filter = None
        if isinstance(classes_filter, list) and len(classes_filter) == 0:
            classes_filter = None

        logging.info(f"[analyze] Using YOLO model: {primary_model_path}")
        logging.info(f"[analyze] Model names: {names_map}")

        # Run primary model (recall-oriented)
        res_list = primary_model.predict(
            source=img_bgr_pre,
            conf=0.05,
            iou=0.45,
            imgsz=1280,
            max_det=300,
            augment=True,
            classes=classes_filter,
            agnostic_nms=True,
            device=_auto_device(),
            verbose=False,
        )
        res = res_list[0] if res_list else None
        logging.info(f"[analyze] Primary predict boxes: {0 if (not res or not getattr(res,'boxes',None)) else len(res.boxes)}")
        if (not res) or (getattr(res, "boxes", None) is None) or (len(res.boxes) == 0):
            logging.info("[analyze] Retrying predict with CPU fallback and lower conf...")
            res_list = primary_model.predict(
                source=img_bgr,
                conf=0.01,
                iou=0.5,
                imgsz=1280,
                max_det=500,
                augment=True,
                classes=classes_filter,
                agnostic_nms=True,
                device="cpu",
                verbose=False,
            )
            res = res_list[0] if res_list else None
            logging.info(f"[analyze] Fallback predict boxes: {0 if (not res or not getattr(res,'boxes',None)) else len(res.boxes)}")

        # Optional: run generic model at higher precision to correct names when overlapping boxes suggest different classes
        generic_res_list = generic_model.predict(
            source=img_bgr,
            conf=0.25,
            iou=0.5,
            imgsz=960,
            max_det=300,
            augment=False,
            agnostic_nms=True,
            device=_auto_device(),
            verbose=False,
        )
        generic_res = generic_res_list[0] if generic_res_list else None

        if res and getattr(res, "boxes", None) is not None and len(res.boxes) > 0:
            boxes = res.boxes
            xyxy = boxes.xyxy.detach().cpu().numpy()
            cls = boxes.cls.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            names = res.names

            # Build candidate objects from primary model
            primary_objects = []
            for i in range(xyxy.shape[0]):
                x1, y1, x2, y2 = xyxy[i]
                cname = names[int(cls[i])] if names and int(cls[i]) in names else str(int(cls[i]))
                cname = _normalize_label(cname)
                conf = float(confs[i])
                primary_objects.append({
                    "class": cname,
                    "confidence": conf,
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                })

            # If generic model produced boxes, use IoU matching to relabel conflicting detections for more accurate names
            if generic_res and getattr(generic_res, "boxes", None) is not None and len(generic_res.boxes) > 0:
                g_boxes = generic_res.boxes
                g_xyxy = g_boxes.xyxy.detach().cpu().numpy()
                g_cls = g_boxes.cls.detach().cpu().numpy()
                g_confs = g_boxes.conf.detach().cpu().numpy()
                g_names = generic_res.names

                for po in primary_objects:
                    best_iou = 0.0
                    best_match = None
                    for j in range(g_xyxy.shape[0]):
                        giou = _bbox_iou(po["bbox"], g_xyxy[j])
                        if giou > best_iou:
                            best_iou = giou
                            best_match = j
                    if best_match is not None and best_iou >= 0.5:
                        # If generic suggests a different class with decent confidence, relabel
                        g_cname = g_names[int(g_cls[best_match])] if g_names and int(g_cls[best_match]) in g_names else str(int(g_cls[best_match]))
                        g_cname = _normalize_label(g_cname_raw)
                        g_conf = float(g_confs[best_match])
                        if g_cname.lower() != po["class"].lower() and g_conf >= po["confidence"] * 0.8:
                            po["class"] = g_cname
                            po["confidence"] = max(po["confidence"], g_conf)

            # Finalize objects and draw
            for po in primary_objects:
                objects.append(po)
                x1, y1, x2, y2 = po["bbox"]
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                cv2.putText(annotated, f"{po['class']} {po['confidence']:.2f}", (int(x1), max(0, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    except Exception:
        # If YOLO not available, skip objects
        pass

    # If no regions, keep original image
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    # Encode annotated image to base64 PNG
    buf = io.BytesIO()
    Image.fromarray(annotated_rgb).save(buf, format="PNG")
    annotated_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    objects_by_class = dict(Counter([o["class"] for o in objects])) if objects else {}

    report = {
        "summary": {
            "total_regions": len(regions),
            "patterns_count": patterns_count,
            "total_objects": len(objects),
            "objects_by_class": objects_by_class,
        },
        "regions": regions,
        "objects": objects,
    }

    # Generate detailed text report using OpenAI (plain text, not JSON)
    detailed_text = _generate_detailed_report_text(report)

    return JSONResponse({
        "report": report,
        "report_text": detailed_text,
        "annotated_image_png_base64": annotated_b64,
    })


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)


def _normalize_label(name: str) -> str:
    n = str(name).lower()
    if any(k in n for k in ["pistol", "handgun", "revolver", "gun"]):
        return "Handgun"
    if "shotgun" in n:
        return "Shotgun"
    if any(k in n for k in ["knife", "blade"]):
        return "Knife"
    if "wallet" in n:
        return "Wallet"
    if "bottle" in n:
        return "Bottle"
    if any(k in n for k in ["wine glass", "glass"]):
        return "Glass"
    if "hammer" in n:
        return "Hammer"
    if "rope" in n:
        return "Rope"
    return name