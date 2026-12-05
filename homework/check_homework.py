import argparse
import csv
import math
from collections import Counter
from pathlib import PurePosixPath

import numpy as np
import torch
from PIL import Image

from benchmark import CPU_BACKENDS, GPU_BACKENDS, REPEATS, WARMUPS, summarize
from common import (ATOL, BATCHES, OPSET, RESULTS, RTOL, SIZES, THREADS, WEIGHTS,
                    checkpoint_path, onnx_path, read_json, sha256)
from export_onnx import comparison, cpu_session, verify_graph
from model_data import load_checkpoint


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def numeric(value, minimum=0):
    return type(value) in (float, int) and math.isfinite(value) and value >= minimum


def near(value, expected):
    return numeric(value) and math.isclose(value, expected, rel_tol=1e-8, abs_tol=1e-9)


def check_dataset():
    path = RESULTS / "data_split.json"
    manifest = read_json(path)
    require(manifest["source"] == "real" and manifest["archive_images"] == sum(manifest["counts"].values()),
            "Не подтверждены реальные исходные изображения.")
    classes = manifest["class_to_idx"]
    require(len(classes) >= 2 and list(classes.values()) == list(range(len(classes)))
            and not {"images", "labels"} & set(classes), "Неверные классы или индексы.")
    used = set()
    for part in ("train", "val", "test"):
        images = manifest["splits"][part]
        require(len(images) == len(set(images)) == manifest["counts"][part]
                and not used.intersection(images), f"Пересечение или нехватка файлов {part}.")
        used.update(images)
        counts = dict(Counter(PurePosixPath(path).parts[1] for path in images))
        require(counts == manifest["class_counts"][part] and set(counts) == set(classes),
                f"Неверное распределение классов {part}.")
    require(all(path.startswith("test/") for path in manifest["splits"]["test"]),
            "Нарушена независимость официального теста.")
    print("ОК: разбиение, классы и независимый тест.")
    return manifest


def check_model(size, manifest):
    path = checkpoint_path(size)
    model, checkpoint = load_checkpoint(size)
    training = read_json(RESULTS / "training" / f"resnet18_{size}.json")
    classes = len(manifest["class_to_idx"])
    require(training["source"] == "real" and training["resolution"] == size
            and training["class_to_idx"] == checkpoint["class_to_idx"] == manifest["class_to_idx"]
            and training["counts"] == manifest["counts"]
            and training["split_sha256"] == checkpoint["split_sha256"] == sha256(RESULTS / "data_split.json")
            and training["checkpoint_sha256"] == sha256(path)
            and training["resize"] == [size, size] and training["device"] in ("cpu", "cuda"),
            f"Неверные настройки, разбиение или файл весов {size}.")
    history = training["history"]
    require(len(history) == training["epochs"] > 0, "Не хватает эпох обучения.")
    for epoch, row in enumerate(history, 1):
        require(row["epoch"] == epoch, "Неверный номер эпохи.")
        for split in ("train", "val"):
            measured = row[split]
            require(measured["images"] == manifest["counts"][split] and numeric(measured["loss"])
                    and numeric(measured["accuracy"]) and measured["accuracy"] <= 1
                    and numeric(measured["seconds"], 1e-12), f"Неверные метрики {split}.")
    best = max(history, key=lambda row: (row["val"]["accuracy"], -row["val"]["loss"]))
    require(best["epoch"] == training["selected_epoch"] == checkpoint["selected_epoch"]
            and numeric(training["test"]["loss"]) and numeric(training["test"]["accuracy"])
            and training["test"]["accuracy"] <= 1 and training["test"]["images"] == manifest["counts"]["test"],
            "Выбранная эпоха или независимый тест не согласованы.")
    require(training["reloaded_input_shape"] == [1, 3, size, size]
            and training["reloaded_output_shape"] == [1, classes], "Ошибочный протокол загрузки модели.")

    output = onnx_path(size)
    verify_graph(output, size, classes)
    record = read_json(RESULTS / "onnx" / f"resnet18_{size}.json")
    require(record["onnx_sha256"] == sha256(output) and record["checkpoint_sha256"] == sha256(path)
            and record["resolution"] == size and record["opset"] == OPSET and record["dtype"] == "float32"
            and record["checker_passed"] and record["dynamic_batch"]
            and record["providers"] == ["CPUExecutionProvider"]
            and record["input_source"] == "real_test_images",
            "Метаданные проверки ONNX не соответствуют файлам.")
    require([row["batch"] for row in record["comparisons"]] == [1, 2, 4]
            and all(row["passed"] and row["shape"] == [row["batch"], classes]
                    and row["atol"] == ATOL and row["rtol"] == RTOL for row in record["comparisons"]),
            "Не все размеры батча прошли исходную проверку ONNX.")
    session = cpu_session(output)
    generator = torch.Generator().manual_seed(7)
    with torch.inference_mode():
        for batch in (1, 3):
            values = torch.rand(batch, 3, size, size, generator=generator)
            expected = model(values).numpy()
            actual = session.run(["logits"], {"images": values.numpy()})[0]
            require(comparison(expected, actual)["passed"], "Логиты весов и ONNX различаются.")
    print(f"ОК: {size}×{size}, веса и ONNX, повторная проверка батчей 1 и 3.")


def check_benchmark(size, device, manifest, archive_rows):
    folder = RESULTS / "benchmark" / device
    document = read_json(folder / f"resnet18_{size}.json")
    backends = CPU_BACKENDS if device == "cpu" else GPU_BACKENDS
    expected = {(batch, backend) for batch in BATCHES for backend in backends}
    rows = document["rows"]
    require(len(rows) == len(expected) and {(row["batch"], row["backend"]) for row in rows} == expected,
            "Неполная матрица бэкендов и батчей.")
    require(document["device"] == device and document["precision"] == "FP32"
            and document["warmups"] == WARMUPS and document["repeats"] == REPEATS
            and document["transfer_timed"] is False
            and document["source"] == "real_test_images_preprocessed_before_timing"
            and len(document["images"]) == len(set(document["images"])) == max(BATCHES)
            and set(document["images"]) <= set(manifest["splits"]["test"]),
            "Неверны устройство, настройки или список входов.")
    baseline = {row["batch"]: row for row in rows if row["backend"] == "pytorch" and row["status"] == "ok"}
    digests = {}
    weights_hash = sha256(checkpoint_path(size))
    expected_counts = dict.fromkeys(backends, 0)
    sampled_backends = set()
    for row in rows:
        batch, backend = row["batch"], row["backend"]
        require(row["resolution"] == size and row["device"] == device and row["precision"] == "FP32"
                and row["input_shape"] == [batch, 3, size, size] and row["checkpoint_sha256"] == weights_hash,
                "Строка не соответствует размеру, весам или устройству.")
        digest = row["input_sha256"]
        require(len(bytes.fromhex(digest)) == 32 and digests.setdefault(batch, digest) == digest,
                "Бэкенды получили разные входы.")
        if row["status"] == "skipped":
            permitted = {"out_of_memory"}
            if device == "cuda" and backend == "torch_tensorrt":
                permitted.add("profile_limit")
            require(row["reason_kind"] in permitted and row["reason"],
                    f"Отсутствует {backend}, батч {batch}: {row['reason']}")
            continue
        require(row["status"] == "ok" and row["parity"]["passed"]
                and row["parity"]["shape"] == [batch, len(manifest["class_to_idx"])],
                "Логиты не проверены.")
        if backend == "onnxruntime":
            require(row["providers"] == ["CPUExecutionProvider"] if device == "cpu"
                    else row["providers"][0] == "CUDAExecutionProvider",
                    "ONNX Runtime выбрал другой провайдер.")
        samples = row["raw_ms"]
        require(len(samples) == REPEATS and all(numeric(value, 1e-12) for value in samples),
                "Нет исходных отсчётов времени.")
        expected_metrics = summarize(samples, batch)
        require(all(near(row[key], value) for key, value in expected_metrics.items()),
                "Статистика не совпадает с исходными отсчётами.")
        require(batch in baseline and near(row["speedup_vs_pytorch"], baseline[batch]["batch_ms"] / row["batch_ms"])
                and row["flops_per_image"] == 2 * row["macs_per_image"]
                and near(row["tflops_per_second"], row["fps"] * row["flops_per_image"] / 1e12),
                "Ошибка ускорения или производительности.")
        if device == "cpu":
            require(not row["gpu_samples"] and row["gpu_utilization_mean_percent"] is None,
                    "К CPU ошибочно приписаны показания GPU.")
        elif document.get("fp32_ceiling"):
            ceiling = document["fp32_ceiling"]["tflops_per_second"]
            require(numeric(ceiling, 1e-12)
                    and near(row["fraction_of_fp32_ceiling"], row["tflops_per_second"] / ceiling),
                    "Неверно вычислена доля теоретического потолка FP32.")
        if device == "cuda" and row["gpu_samples"]:
            utilization = [sample["utilization_percent"] for sample in row["gpu_samples"]]
            require(all(numeric(value) and value <= 100 for value in utilization)
                    and near(row["gpu_utilization_mean_percent"], sum(utilization) / len(utilization)),
                    "Некорректные показания загрузки GPU.")
            sampled_backends.add(backend)
        expected_counts[backend] += 1
    require(all(count >= 2 for count in expected_counts.values()), "Слишком мало измеренных комбинаций.")
    if device == "cuda":
        require(sampled_backends == set(backends), "Не для всех GPU-бэкендов измерена загрузка.")
    archive_rows.extend(rows)
    print(f"ОК: {device} {size}×{size}, измерено {sum(expected_counts.values())}/{len(expected)} комбинаций.")


def check_plots(device, expected):
    directory = RESULTS / "plots" / device
    for name in ("fps_by_resolution", "fps_by_batch", "speedup_vs_pytorch"):
        with Image.open(directory / f"{name}.png") as image:
            require(image.format == "PNG", f"Неверный график {name}.")
            image.verify()
    with (RESULTS / "benchmark" / device / "benchmark.csv").open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    require(len(table) == len(expected), "CSV не покрывает полную матрицу.")
    for row, graph_source in zip(table, expected):
        require((int(row["resolution"]), int(row["batch"]), row["backend"], row["device"], row["status"])
                == tuple(graph_source[key] for key in ("resolution", "batch", "backend", "device", "status")),
                "Строка CSV отличается от JSON.")
        if row["status"] == "ok":
            require(all(near(float(row[key]), graph_source[key])
                        for key in ("batch_ms", "image_ms", "std_ms", "fps", "speedup_vs_pytorch")),
                    "Числа CSV не совпадают с JSON.")
    print(f"ОК: {device}, CSV и три графика.")


def check_trt(size):
    result_path = RESULTS / "trt" / f"resnet18_{size}.json"
    record = read_json(result_path)
    require(record.get("inference_verified") is True,
            f"Инференс TensorRT не подтверждён: {record.get('reason')}.")
    require(record["device"] == "cuda" and record["precision"] == "FP32"
            and record["checkpoint_sha256"] == sha256(checkpoint_path(size))
            and record["engine_sha256"] == sha256(WEIGHTS / f"resnet18_{size}_trt.pth")
            and record["profile"]["min"] == 1
            and {row["batch"] for row in record["comparisons"]}
                == {record["profile"][key] for key in ("min", "opt", "max")}
            and all(row["passed"] for row in record["comparisons"]),
            "Неверный профиль или результаты проверки движка.")
    print(f"ОК: TensorRT {size}×{size}, подтверждён инференс из сохранённого файла.")


def main():
    parser = argparse.ArgumentParser(description="Проверяет CPU-комплект и, по запросу, полную GPU-матрицу.")
    parser.add_argument("--full", action="store_true", help="Требовать также CUDA ONNX Runtime и Torch-TensorRT")
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    errors = []

    def attempt(label, check, *arguments):
        try:
            return check(*arguments)
        except Exception as error:
            errors.append(f"{label} · {error}.")
            return None

    manifest = attempt("Данные · results/data_split.json", check_dataset)
    if manifest:
        for size in SIZES:
            attempt(f"Задание 1/2 · веса и ONNX {size}", check_model, size, manifest)
        rows = []
        for size in SIZES:
            attempt(f"Задание 2 · results/benchmark/cpu/resnet18_{size}.json",
                    check_benchmark, size, "cpu", manifest, rows)
        attempt("Задание 4 · CPU графики и CSV", check_plots, "cpu", rows)
    print("CPU: " + ("проверено." if not errors else "есть ошибки."))
    if args.full:
        before = len(errors)
        rows = []
        for size in SIZES:
            attempt(f"Задание 2 · results/trt/resnet18_{size}.json", check_trt, size)
            if manifest:
                attempt(f"Задание 2 · results/benchmark/cuda/resnet18_{size}.json",
                        check_benchmark, size, "cuda", manifest, rows)
        attempt("Задание 4 · CUDA графики и CSV", check_plots, "cuda", rows)
        print("CUDA и Torch-TensorRT: " + ("проверено." if len(errors) == before else "есть ошибки."))
    for error in errors:
        print(error)
    print(f"Замечаний: {len(errors)}.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

