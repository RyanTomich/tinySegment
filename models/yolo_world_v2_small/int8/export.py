from ultralytics import YOLOWorld
from pathlib import Path

WEIGHTS = "yolov8s-worldv2.pt"
IMGSZ = 640
CALIBRATION_DATA = "coco128.yaml"

ROOT = Path(__file__).resolve().parent


def export_model(quantize):
    model = YOLOWorld(WEIGHTS)

    kwargs = {
        "format": "onnx",
        "imgsz": IMGSZ,
        "device": "cpu",
        "dynamic": False,
    }

    if quantize:
        kwargs["quantize"] = 8
        kwargs["data"] = CALIBRATION_DATA

    exported_path = Path(model.export(**kwargs))

    name = "model_int8.onnx" if quantize else "model_fp32.onnx"
    output_path = ROOT / name
    exported_path.replace(output_path)

    print(f"Exported: {output_path}")
    return output_path


if __name__ == "__main__":
    export_model(quantize=False)
    export_model(quantize=True)