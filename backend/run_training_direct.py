from app.main import run_training, _auto_device

opts = {
    "need_crime": True,
    "need_stains": True,
    "model_variant": "yolov8m",
    "epochs": 1,
    "imgsz": 640,
    "batch": 16,
    "workers": 2,
    "device": _auto_device(None),
    "hparams": {
        "patience": 50,
        "cos_lr": True,
        "lr0": 0.01,
        "lrf": 0.1,
        "mixup": 0.0,
        "mosaic": 0.7,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
    },
}

run_training(opts)
print("Training complete. Weights saved under backend/models.")

