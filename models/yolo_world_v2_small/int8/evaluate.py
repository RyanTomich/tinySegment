from ultralytics import YOLO
from pathlib import Path
import argparse
import csv

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="coco8.yaml")
args = parser.parse_args()


def evaluate(model_path):
    model = YOLO(str(model_path), task="detect")

    metrics = model.val(
        data=args.data,
        imgsz=640,
        batch=1,
        device="cpu",
        plots=False,
        workers=0,
        rect=False,
    )

    return {
        "mAP50": metrics.box.map50,
        "mAP50-95": metrics.box.map,
        "precision": metrics.box.mp,
        "recall": metrics.box.mr,
    }


if __name__ == "__main__":
    fp32 = evaluate(ROOT / "model_fp32.onnx")
    int8 = evaluate(ROOT / "model_int8.onnx")

    print("\nAccuracy comparison")
    print(f"{'Metric':<15}{'FP32':>10}{'INT8':>10}{'Change':>10}")

    for key in fp32:
        change = int8[key] - fp32[key]

        print(
            f"{key:<15}"
            f"{fp32[key]:>10.4f}"
            f"{int8[key]:>10.4f}"
            f"{change:>+10.4f}"
        )

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    dataset = Path(args.data).stem

    with open(results_dir / f"accuracy_{dataset}.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "fp32", "int8", "change"])

        for key in fp32:
            writer.writerow([
                key, fp32[key], int8[key],
                int8[key] - fp32[key]
            ])