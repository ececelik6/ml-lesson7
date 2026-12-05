import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import BATCHES, RESULTS, SIZES, read_json


LABELS = {"pytorch": "PyTorch", "onnxruntime": "ONNX Runtime", "torch_tensorrt": "Torch-TensorRT"}


def records(device):
    folder = RESULTS / "benchmark" / device
    return [row for size in SIZES for row in read_json(folder / f"resnet18_{size}.json")["rows"]]


def plot(device):
    """Рисует сравнения одного устройства и одной точности."""
    rows = records(device)
    clean = [row for row in rows if row["status"] == "ok"]
    if not clean:
        raise ValueError(f"Нет успешных замеров {device}.")
    labels = [backend for backend in LABELS if any(row["backend"] == backend for row in clean)]
    name = "CPU" if device == "cpu" else "GPU CUDA"
    output = RESULTS / "plots" / device
    output.mkdir(parents=True, exist_ok=True)

    def series(axis, rows, xkey):
        for backend in labels:
            subset = [row for row in rows if row["backend"] == backend]
            axis.plot([row[xkey] for row in subset], [row["fps"] for row in subset],
                      marker="o", label=LABELS[backend])
        axis.legend()
        axis.grid(alpha=0.25)
        axis.set_ylabel("Кадров в секунду")

    fig, axis = plt.subplots(figsize=(8, 4))
    series(axis, [row for row in clean if row["batch"] == 8], "resolution")
    axis.set_xticks(SIZES, [f"{size}×{size}" for size in SIZES])
    axis.set(title=f"Разрешение и FPS · {name} · FP32 · батч 8", xlabel="Размер изображения, пикс.")
    fig.tight_layout()
    fig.savefig(output / "fps_by_resolution.png", dpi=145)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4))
    series(axis, [row for row in clean if row["resolution"] == 224], "batch")
    axis.set_xscale("log", base=2)
    axis.set_xticks(BATCHES, BATCHES)
    axis.set(title=f"Размер батча и FPS · {name} · FP32 · 224×224", xlabel="Изображений в батче")
    fig.tight_layout()
    fig.savefig(output / "fps_by_batch.png", dpi=145)
    plt.close(fig)

    compared = [name for name in labels if name != "pytorch"]
    if not compared:
        raise ValueError("Нет альтернативного бэкенда для графика ускорения.")
    fig, axes = plt.subplots(len(compared), 1, figsize=(9, 3.8 * len(compared)), squeeze=False)
    for axis, backend in zip(axes[:, 0], compared):
        speeds = {(row["resolution"], row["batch"]): row["speedup_vs_pytorch"] for row in clean
                  if row["backend"] == backend and row["speedup_vs_pytorch"] is not None}
        values = np.array([[speeds.get((size, batch), np.nan) for batch in BATCHES] for size in SIZES])
        image = axis.imshow(np.ma.masked_invalid(values), cmap="RdYlGn", aspect="auto",
                            vmin=min(0.8, np.nanmin(values)), vmax=max(1.2, np.nanmax(values)))
        for y, row in enumerate(values):
            for x, value in enumerate(row):
                axis.text(x, y, f"{value:.2f}×" if np.isfinite(value) else "нет",
                          ha="center", va="center", fontsize=9)
        axis.set_xticks(range(len(BATCHES)), BATCHES)
        axis.set_yticks(range(len(SIZES)), [f"{size}×{size}" for size in SIZES])
        axis.set(title=f"{LABELS[backend]} относительно PyTorch · {name} · FP32",
                 xlabel="Изображений в батче", ylabel="Разрешение")
        fig.colorbar(image, ax=axis, label="Кратность ускорения")
    fig.tight_layout()
    fig.savefig(output / "speedup_vs_pytorch.png", dpi=145)
    plt.close(fig)

    fields = ("backend", "device", "precision", "resolution", "batch", "providers", "status",
              "batch_ms", "std_ms", "image_ms", "fps", "speedup_vs_pytorch", "macs_per_image",
              "flops_per_image", "tflops_per_second", "fraction_of_fp32_ceiling",
              "gpu_utilization_mean_percent",
              "reason_kind", "reason")
    path = RESULTS / "benchmark" / device / "benchmark.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "providers": ";".join(row.get("providers", []))})


def main():
    parser = argparse.ArgumentParser(description="Строит графики по наблюдаемым замерам.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    plot(args.device)


if __name__ == "__main__":
    main()

