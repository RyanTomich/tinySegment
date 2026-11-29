import time
import numpy as np
import onnxruntime as ort
from pathlib import Path

ROOT = Path(__file__).resolve().parent

IMGSZ = 640
WARMUP = 20
NUM_RUNS = 100
NUM_THREADS = 4


def benchmark(model_path, image):
    options = ort.SessionOptions()
    options.intra_op_num_threads = NUM_THREADS
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name
    inputs = {input_name: image}

    # Warmup
    for _ in range(WARMUP):
        session.run(None, inputs)

    # Measure latency
    times = []

    for _ in range(NUM_RUNS):
        start = time.perf_counter()
        session.run(None, inputs)
        end = time.perf_counter()

        times.append((end - start) * 1000)

    return {
        "size_mb": model_path.stat().st_size / 1e6,
        "mean_ms": np.mean(times),
        "median_ms": np.median(times),
        "std_ms": np.std(times),
        "p95_ms": np.percentile(times, 95),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    image = rng.random(
        (1, 3, IMGSZ, IMGSZ),
        dtype=np.float32,
    )

    fp32 = benchmark(ROOT / "model_fp32.onnx", image)
    int8 = benchmark(ROOT / "model_int8.onnx", image)

    for name, result in [("FP32", fp32), ("INT8", int8)]:
        print(f"\n{name}")

        for key, value in result.items():
            print(f"{key}: {value:.2f}")

    speedup = fp32["mean_ms"] / int8["mean_ms"]
    compression = fp32["size_mb"] / int8["size_mb"]

    print(f"\nSpeedup: {speedup:.2f}x")
    print(f"Compression: {compression:.2f}x")